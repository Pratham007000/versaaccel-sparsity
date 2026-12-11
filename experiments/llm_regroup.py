"""Week 3: exact output-channel regrouping (§2.8) for TinyLlama-1.1B.

Reorders output channels so a tile's weight zeros line up, under the constraints
that keep the network's output unchanged:

  residual stream (2048)  one order shared by every o_proj and down_proj output; the
                          embedding columns, every RMSNorm weight, the q/k/v/gate/up
                          input columns, the final norm and lm_head's input columns
                          follow it
  MLP hidden (5632)       per layer, gate and up rows share one order; down's input
                          columns follow it
  value heads (4 x 64)    per layer, v rows permuted within each kv head; o_proj's
                          input columns for every query head of that group follow
  q, k                    NOT permuted: RoPE pairs dimension j with j+64 at frequency
                          theta_j, so reordering them changes the attention scores

Orders come from tile_geometry.greedy_tiles, one per narrow-edge width NC.
Activations in this model have no exact zeros (llm_tile_shape.py), so a layer's
skip cycles equal the static weights-only count W(s); the per-layer shape is the
argmin of W over the five shapes, with and without regrouping.

Exactness is checked by applying the NC = 4 orders to the model and comparing
logits and perplexity against the unpermuted pruned model.

Usage: python experiments/llm_regroup.py
Writes results/llm_regroup.csv.
"""
import gc, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                              # noqa: E402
from tile_shape import SHAPES                                           # noqa: E402
from tile_shape_prior import weight_only_cycles                         # noqa: E402
import llm_tile_shape as L                                              # noqa: E402

SEQ = 128
NCS = sorted({nc for _, nc in SHAPES})


def groups(model):
    """[(member layer names, block or None)] for rows that must share one order."""
    n = len(model.model.layers)
    res = [[f"model.layers.{i}.self_attn.o_proj" for i in range(n)]
           + [f"model.layers.{i}.mlp.down_proj" for i in range(n)]]
    out = [(res[0], None)]
    for i in range(n):
        p = f"model.layers.{i}."
        out.append(([p + "mlp.gate_proj", p + "mlp.up_proj"], None))
        cfg = model.config
        out.append(([p + "self_attn.v_proj"],
                     getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads))
    return out


def orders_for(model, nz, NC):
    od = {}
    for members, block in groups(model):
        Z = np.concatenate([nz[m] for m in members], axis=1)
        if block is None:
            o = tg.greedy_tiles(Z, NC)
        else:
            o = np.concatenate([b + tg.greedy_tiles(Z[b:b + block], NC)
                                for b in range(0, Z.shape[0], block)])
        for m in members:
            od[m] = o
    return od


@torch.no_grad()
def apply_orders(model, od):
    """Permute the model in place with orders od (exact rewrite)."""
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    grp = cfg.num_attention_heads // nkv
    s = torch.as_tensor(od[f"model.layers.0.self_attn.o_proj"])           # residual order
    model.model.embed_tokens.weight.data = model.model.embed_tokens.weight.data[:, s]
    model.model.norm.weight.data = model.model.norm.weight.data[s]
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight.data = model.lm_head.weight.data[:, s]
    for i, layer in enumerate(model.model.layers):
        a, m = layer.self_attn, layer.mlp
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            norm.weight.data = norm.weight.data[s]
        for lin in (a.q_proj, a.k_proj, a.v_proj, m.gate_proj, m.up_proj):
            lin.weight.data = lin.weight.data[:, s]
        a.o_proj.weight.data = a.o_proj.weight.data[s]
        m.down_proj.weight.data = m.down_proj.weight.data[s]
        pi = torch.as_tensor(od[f"model.layers.{i}.mlp.gate_proj"])
        m.gate_proj.weight.data = m.gate_proj.weight.data[pi]
        m.up_proj.weight.data = m.up_proj.weight.data[pi]
        m.down_proj.weight.data = m.down_proj.weight.data[:, pi]
        rho = torch.as_tensor(od[f"model.layers.{i}.self_attn.v_proj"])     # [nkv*hd]
        a.v_proj.weight.data = a.v_proj.weight.data[rho]
        r = rho.view(nkv, hd) - torch.arange(nkv).unsqueeze(1) * hd          # local per kv head
        cols = torch.cat([h * hd + r[h // grp] for h in range(cfg.num_attention_heads)])
        a.o_proj.weight.data = a.o_proj.weight.data[:, cols]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(L.MODEL_ID)
    calib = L.texts("train", 32, 256, tok, seed=1)
    ppl_seqs = L.texts("test", 4, 512, tok, seed=2)
    probe = L.texts("validation", 1, SEQ, tok, seed=0)[0]
    rows, norms = [], None
    for variant in ("magnitude50", "wanda50", "wanda24"):
        t = time.time()
        model = L.load()
        if variant.startswith("wanda") and norms is None:
            norms = L.input_norms(model, calib)
        L.prune(model, variant, norms)
        lin = dict(L.linears(model))
        nz = {n: (m.weight.data != 0).numpy() for n, m in lin.items()}
        ods = {}
        for NC in NCS:
            ods[NC] = orders_for(model, nz, NC)
        print(f"  {variant}: orders {time.time()-t:.0f}s", flush=True)
        for n in lin:
            for NR, NC in SHAPES:
                b = nz[n]
                br = b[ods[NC][n]] if n in ods[NC] else b
                rows.append(dict(model=f"tinyllama_{variant}", layer=n, NR=NR, NC=NC,
                                 W=weight_only_cycles(b, SEQ, NR, NC),
                                 W_regrouped=weight_only_cycles(br, SEQ, NR, NC)))
        # exactness: apply the NC=4 orders and compare
        ref_logits = model(probe).logits.float()
        p0 = L.perplexity(model, ppl_seqs)
        apply_orders(model, ods[4])
        new_logits = model(probe).logits.float()
        p1 = L.perplexity(model, ppl_seqs)
        diff = (ref_logits - new_logits).abs().max().item()
        same = (ref_logits.argmax(-1) == new_logits.argmax(-1)).float().mean().item()
        rows.append(dict(model=f"tinyllama_{variant}", layer="__check__", NR=0, NC=4,
                         W=p0, W_regrouped=p1, max_logit_diff=diff, top1_agree=same,
                         logit_scale=ref_logits.abs().max().item()))
        print(f"  {variant}: perplexity {p0:.3f} -> {p1:.3f} after regrouping; max |logit diff| "
              f"{diff:.3g} (scale {ref_logits.abs().max().item():.1f}), top-1 agree {same:.1%}"
              f"  ({time.time()-t:.0f}s)", flush=True)
        del model, nz, ods
        gc.collect()
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(tg.RESULTS, "llm_regroup.csv"), index=False)
    x = d[d.layer != "__check__"]
    print("\nWhole-model prefill speedup over fixed 16x16 (original order), per-layer best shape")
    for m, y in x.groupby("model"):
        ref = y[(y.NR == 16)].W.sum()
        best = y.groupby("layer").W.min().sum()
        ref_r = y[(y.NR == 16)].W_regrouped.sum()
        best_r = y.groupby("layer").W_regrouped.min().sum()
        pick = y.loc[y.groupby("layer").W_regrouped.idxmin()]
        mix = (pick.NR.astype(str) + "x" + pick.NC.astype(str)).value_counts().to_dict()
        print(f"  {m:24s} shape only {ref/best:.3f}   16x16 regrouped {ref/ref_r:.3f}   "
              f"shape + regrouping {ref/best_r:.3f}   shapes {mix}")


if __name__ == "__main__" and "--check-fp32" not in sys.argv:
    main()


def check_fp32(n_layers=2, variant="wanda50"):
    """Exactness in fp32 on the first n_layers of the model (memory: the full fp32
    model does not fit next to anything else on 8 GB). bfloat16 runs above differ
    only by summation-order rounding; this shows the rewrite itself is exact."""
    from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(L.MODEL_ID)
    cfg.num_hidden_layers = n_layers
    model = AutoModelForCausalLM.from_pretrained(L.MODEL_ID, config=cfg,
                                                 torch_dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(L.MODEL_ID)
    norms = L.input_norms(model, L.texts("train", 8, 256, tok, seed=1))
    L.prune(model, variant, norms)
    nz = {n: (m.weight.data != 0).numpy() for n, m in L.linears(model)}
    probe = L.texts("validation", 1, SEQ, tok, seed=0)[0]
    ref = model(probe).logits
    apply_orders(model, orders_for(model, nz, 4))
    new = model(probe).logits
    d = (ref - new).abs().max().item()
    print(f"fp32, {n_layers} layers, {variant}: max |logit diff| {d:.3g} "
          f"(scale {ref.abs().max().item():.1f}), top-1 agree "
          f"{(ref.argmax(-1) == new.argmax(-1)).float().mean().item():.1%}")
    return d


if __name__ == "__main__" and "--check-fp32" in sys.argv:
    check_fp32()
