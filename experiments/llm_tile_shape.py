"""C4: the tile-shape study on an LLM pruned the way LLMs are pruned today.

Model: TinyLlama-1.1B (TinyLlama/TinyLlama_v1.1, 22 decoder layers, 154 linear
layers; lm_head excluded, as Wanda leaves it dense).

Weights are held in bfloat16 (memory); scores and norms are computed in fp32.

Pruning (all linear layers of the decoder, per output row, one shot):
  dense
  magnitude50   lowest |W| in each output row          (the usual baseline)
  wanda50       lowest |W| * ||X_j||_2 in each output row   (Wanda, Sun et al., ICLR 2024)
  wanda24       Wanda score, 2 of every 4 consecutive inputs kept (NVIDIA 2:4)
Wanda here is implemented from the paper's formula, one shot: input norms come
from the DENSE model on the calibration text (the reference code re-collects
them layer by layer after pruning earlier layers). Perplexity is reported so the
pruned models can be checked against published Wanda numbers.

Shape study: prefill of 128-token WikiText-2 validation sequences; per input,
layer and shape the dense and skip cycles exactly as tile_shape.cycles_rect
counts them (256 PEs, five shapes), plus W(s), the static weights-only cycles
the A2 rule uses. Inputs 0..n/2-1 calibrate, the rest are held out.

Usage: python experiments/llm_tile_shape.py [--n 200] [--calib 32] [--ppl 16]
Writes results/llm_tile_shape_by_input.csv, results/llm_tile_shape_static.csv,
results/llm_pruning_ppl.csv.
"""
import argparse, gc, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                       # noqa: E402
from tile_shape import SHAPES                    # noqa: E402

MODEL_ID = "TinyLlama/TinyLlama_v1.1"
VARIANTS = ["dense", "magnitude50", "wanda50", "wanda24"]
torch.set_grad_enabled(False)


DTYPE = torch.bfloat16      # fp32 (4.4 GB) thrashes on an 8 GB machine


def load():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE).eval()


def linears(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and n.startswith("model.layers.")]


def texts(split, n, L, tok, seed=0):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    starts = np.random.default_rng(seed).choice(len(ids) - L - 1, n, replace=False)
    return [ids[s:s + L].unsqueeze(0) for s in np.sort(starts)]


def input_norms(model, calib):
    """Per input feature ||X_j||_2 over the calibration tokens, for every linear."""
    acc, hooks = {}, []
    for n, m in linears(model):
        def fn(mod, inp, out, n=n):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            acc[n] = acc.get(n, 0) + (x * x).sum(0)
        hooks.append(m.register_forward_hook(fn))
    for x in calib:
        model(x)
    for h in hooks:
        h.remove()
    return {n: v.sqrt() for n, v in acc.items()}


def prune(model, variant, norms):
    for n, m in linears(model):
        W = m.weight.data                                   # [out, in]
        score = W.float().abs() if variant == "magnitude50" else W.float().abs() * norms[n].unsqueeze(0)
        if variant == "wanda24":
            g = score.reshape(W.shape[0], -1, 4)
            keep = torch.zeros_like(g, dtype=torch.bool)
            keep.scatter_(2, g.topk(2, dim=2).indices, True)
            mask = keep.reshape(W.shape)
        else:
            k = W.shape[1] // 2
            thr = score.kthvalue(k, dim=1, keepdim=True).values
            mask = score > thr
        W.mul_(mask.to(W.dtype))


def perplexity(model, seqs):
    nll, cnt = 0.0, 0
    for x in seqs:
        out = model(x, labels=x)
        nll += out.loss.item() * (x.shape[1] - 1)
        cnt += x.shape[1] - 1
    return math.exp(nll / cnt)


def b_tiles(b_nz):
    """Per NC: the [n_tj, K] 'any nonzero in this column tile' map (input-independent)."""
    out = {}
    for NC in {nc for _, nc in SHAPES}:
        bt = tg._pad_rows(b_nz, NC).reshape(-1, NC, b_nz.shape[1]).any(axis=1)
        out[NC] = (bt.shape[0], bt.sum(0).astype(np.float64))   # n_tj, per-k count
    return out


def main():
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--calib", type=int, default=32)
    ap.add_argument("--ppl", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    calib = texts("train", args.calib, 256, tok, seed=1)
    evals = texts("validation", args.n, args.seq, tok, seed=0)
    ppl_seqs = texts("test", args.ppl, 512, tok, seed=2)

    rows, static, ppl = [], [], []
    norms = None
    for variant in VARIANTS:
        t = time.time()
        model = load()
        if variant.startswith("wanda") and norms is None:
            norms = input_norms(model, calib)
        if variant != "dense":
            prune(model, variant, norms)
        p = perplexity(model, ppl_seqs)
        lin = linears(model)
        BT = {}
        for n, m in lin:
            b_nz = (m.weight.data != 0).numpy()               # [P, K]
            BT[n] = b_tiles(b_nz)
            sp = 1 - b_nz.mean()
            for NR, NC in SHAPES:
                n_tj, colsum = BT[n][NC]
                n_ti = -(-args.seq // NR)
                static.append(dict(model=f"tinyllama_{variant}", layer=n, NR=NR, NC=NC,
                                   W=float(n_ti * colsum.sum()) + n_ti * n_tj * (NR + NC),
                                   weight_sparsity=sp))
        ppl.append(dict(model=f"tinyllama_{variant}", ppl=p,
                        weight_sparsity=float(np.mean([1 - (m.weight.data != 0).float().mean().item()
                                                       for _, m in lin]))))
        print(f"  {variant:12s} perplexity {p:8.2f}   ({time.time()-t:.0f}s)", flush=True)

        cur = {}
        hooks = []
        for n, m in lin:
            def fn(mod, inp, out, n=n):
                cur[n] = (inp[0].reshape(-1, inp[0].shape[-1]) != 0).numpy()
            hooks.append(m.register_forward_hook(fn))
        for i, x in enumerate(evals):
            cur.clear()
            model(x)
            for n, A in cur.items():
                K = A.shape[1]
                for NR, NC in SHAPES:
                    a_t = tg._pad_rows(A, NR).reshape(-1, NR, K).any(axis=1)
                    n_tj, colsum = BT[n][NC]
                    n_ti = a_t.shape[0]
                    active = float((a_t.sum(0) * colsum).sum())
                    rows.append((f"tinyllama_{variant}", i, n, NR, NC,
                                 n_ti * n_tj * (K + NR + NC - 1), active + n_ti * n_tj * (NR + NC),
                                 1 - A.mean()))
            if (i + 1) % 50 == 0:
                print(f"    {variant}: {i+1}/{len(evals)}  {time.time()-t:.0f}s", flush=True)
        for h in hooks:
            h.remove()
        del model, BT
        gc.collect()

    R = tg.RESULTS
    pd.DataFrame(rows, columns=["model", "input", "layer", "NR", "NC", "dense", "skip",
                                "act_sparsity"]).to_csv(os.path.join(R, "llm_tile_shape_by_input.csv"),
                                                        index=False)
    pd.DataFrame(static).to_csv(os.path.join(R, "llm_tile_shape_static.csv"), index=False)
    pd.DataFrame(ppl).to_csv(os.path.join(R, "llm_pruning_ppl.csv"), index=False)
    print(pd.DataFrame(ppl).to_string(index=False))


if __name__ == "__main__":
    main()
