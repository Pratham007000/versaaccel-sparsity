"""C5 / C4: tile-shape policies on per-input data, with bootstrap confidence intervals.

Inputs (per-input cycle counts, written by tile_shape.py --per-input N and by
llm_tile_shape.py):
  results/tile_shape_by_input_n{N}_resnet_bert.csv   ResNet-50 and BERT
  results/llm_tile_shape_by_input.csv               TinyLlama-1.1B
The first half of each model's inputs calibrates the per-layer choice, the second
half is held out. Policies are those of tile_shape_prior.py (SPOTS-style,
ReDas-style, one-sided + structure, static rule, profiled, oracle). The speedup
is over a fixed 16x16 array with skipping, summed over all layers of the model
(a whole-network prefill / inference), with a 95% percentile bootstrap interval
over the held-out inputs (2,000 resamples).

Usage: python experiments/tile_shape_policies.py [--n 200]
Writes results/tile_shape_policies.csv.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                 # noqa: E402
from tile_shape import SHAPES                              # noqa: E402
from tile_shape_prior import ACT_NARROW, WEIGHT_GAIN, relu_input, static_W  # noqa: E402

POLICIES = ["spots_style", "redas_style", "one_sided_struct", "ours_static_rule",
            "ours_profiled", "oracle"]


def choose(cal, held_tot, W, relu, policy):
    """Per layer, the chosen shape index into SHAPES.
    cal / held_tot: dict layer -> [n_shapes] summed dense/skip arrays."""
    pick = {}
    for layer in cal["skip"]:
        idx = range(len(SHAPES))
        act = [i for i, s in enumerate(SHAPES) if s in ACT_NARROW]
        if policy == "spots_style":
            c = min(act, key=lambda i: cal["dense"][layer][i])
        elif policy == "redas_style":
            c = min(idx, key=lambda i: cal["dense"][layer][i])
        elif policy == "one_sided_struct":
            c = min(act, key=lambda i: cal["skip"][layer][i])
        elif policy == "ours_profiled":
            c = min(idx, key=lambda i: cal["skip"][layer][i])
        elif policy == "oracle":
            c = min(idx, key=lambda i: held_tot[layer][i])
        else:                                                   # static rule
            w = W[layer]
            best = min(idx, key=lambda i: w[i])
            gain = w[SHAPES.index((16, 16))] / w[best]
            c = min(act, key=lambda i: w[i]) if (relu(layer) and gain < WEIGHT_GAIN) else best
        pick[layer] = c
    return pick


def evaluate(df, W, relu, model, rng, B=2000):
    """df: one model, one variant; columns input, layer, NR, NC, dense, skip."""
    df = df.assign(s=[SHAPES.index((a, b)) for a, b in zip(df.NR, df.NC)])
    inputs = np.sort(df.input.unique())
    n_cal = len(inputs) // 2
    cal_in, held_in = inputs[:n_cal], inputs[n_cal:]
    layers = sorted(df.layer.unique())
    # skip[layer] -> array [n_inputs, n_shapes]
    piv = {k: df.pivot_table(index=["layer", "input"], columns="s", values=k).sort_index()
           for k in ("dense", "skip")}
    cube = {k: {l: piv[k].loc[l].reindex(inputs).to_numpy() for l in layers} for k in piv}
    cal = {k: {l: cube[k][l][:n_cal].sum(0) for l in layers} for k in cube}
    held_tot = {l: cube["skip"][l][n_cal:].sum(0) for l in layers}
    i16 = SHAPES.index((16, 16))
    ref = sum(cube["skip"][l][n_cal:, i16] for l in layers)               # per held-out input
    out, totals = {}, []
    nz = (df[df.s == i16].groupby("input").nz.sum().reindex(held_in).sum()
          if "nz" in df else np.nan)
    totals.append(("fixed_16x16", ref.sum(), nz))
    idx = rng.integers(0, len(held_in), size=(B, len(held_in)))
    for p in POLICIES:
        pick = choose(cal, held_tot, W, relu, p)
        tot = sum(cube["skip"][l][n_cal:, pick[l]] for l in layers)
        sp = ref.sum() / tot.sum()
        totals.append((p, tot.sum(), nz))
        bs = ref[idx].sum(1) / tot[idx].sum(1)
        out[p] = (sp, *np.percentile(bs, [2.5, 97.5]))
        if p == "ours_static_rule":
            orc = choose(cal, held_tot, W, relu, "oracle")
            out["static_match"] = (np.mean([pick[l] == orc[l] for l in layers]),) * 3
    return out, len(cal_in), len(held_in), totals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows, tots = [], []

    gz = lambda f: f if os.path.exists(f) else f + ".gz"     # raw files are committed gzipped
    f = gz(os.path.join(tg.RESULTS, f"tile_shape_by_input_n{args.n}_resnet_bert.csv"))
    if os.path.exists(f):
        d = pd.read_csv(f)
        d = d[d.kind == "virtual"]
        Wt = static_W(d.drop_duplicates(["model", "layer"]))
        for m, x in d.groupby("model"):
            w = Wt[Wt.model == m]
            W = {l: [w[(w.layer == l) & (w.NR == a) & (w.NC == b)].W.iloc[0] for a, b in SHAPES]
                 for l in x.layer.unique()}
            for v in ("original", "wshared"):
                res, nc, nh, tt = evaluate(x[x.variant == v], W, lambda l: relu_input(m, l), m, rng)
                tots += [dict(model=m, variant=v, policy=p_, cycles=c_, nzmac=z_) for p_, c_, z_ in tt]
                rows.append(dict(model=m, variant=v, n_cal=nc, n_held=nh,
                                 **{f"{k}{s}": res[k][j] for k in res
                                    for j, s in enumerate(("", "_lo", "_hi"))}))
    f = gz(os.path.join(tg.RESULTS, "llm_tile_shape_by_input.csv"))
    if os.path.exists(f):
        d = pd.read_csv(f)
        st = pd.read_csv(os.path.join(tg.RESULTS, "llm_tile_shape_static.csv"))
        dims = {"q_proj": (2048, 2048), "k_proj": (2048, 256), "v_proj": (2048, 256),
                "o_proj": (2048, 2048), "gate_proj": (2048, 5632), "up_proj": (2048, 5632),
                "down_proj": (5632, 2048)}                 # TinyLlama-1.1B (K, P)
        for m, x in d.groupby("model"):
            w = st[st.model == m]
            ws = w.drop_duplicates("layer").set_index("layer").weight_sparsity
            # non-zero products ~ (1 - activation zeros) * M * nnz(W): LLM activations are
            # almost dense, so the independence assumption costs little
            K_P = x.layer.map(lambda l: dims[l.rsplit(".", 1)[1]])
            x = x.assign(nz=(1 - x.act_sparsity) * 128 * (1 - x.layer.map(ws))
                         * K_P.map(lambda t: t[0] * t[1]))
            W = {l: [w[(w.layer == l) & (w.NR == a) & (w.NC == b)].W.iloc[0] for a, b in SHAPES]
                 for l in x.layer.unique()}
            res, nc, nh, tt = evaluate(x, W, lambda l: False, m, rng)
            tots += [dict(model=m, variant="original", policy=p_, cycles=c_, nzmac=z_) for p_, c_, z_ in tt]
            rows.append(dict(model=m, variant="original", n_cal=nc, n_held=nh,
                             **{f"{k}{s}": res[k][j] for k in res
                                for j, s in enumerate(("", "_lo", "_hi"))}))
    pd.DataFrame(tots).to_csv(os.path.join(tg.RESULTS, "tile_shape_policy_totals.csv"), index=False)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(tg.RESULTS, "tile_shape_policies.csv"), index=False)
    print("Whole-model speedup over fixed 16x16 with skipping, held-out inputs, 95% bootstrap CI\n")
    for _, r in s.iterrows():
        print(f"{r.model:22s} {r.variant:8s} n={int(r.n_cal)}+{int(r.n_held)}  static-rule match "
              f"{r.static_match:5.1%}")
        print("    " + "   ".join(f"{p.replace('_style','').replace('ours_','')} {r[p]:.3f} "
                                  f"[{r[p+'_lo']:.3f},{r[p+'_hi']:.3f}]" for p in POLICIES))


if __name__ == "__main__":
    main()
