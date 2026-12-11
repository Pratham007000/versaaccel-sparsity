"""B1 + A2: the tile-shape result against prior-art shape policies, and a
compile-time rule for choosing the shape.

Reads results/tile_shape.csv (tile_shape.py: per layer x shape, cycles on the
calibration half and the held-out half of the inputs, 256 PEs). Every policy
picks one shape per layer WITHOUT looking at the held-out inputs; all are scored
on held-out skip cycles, relative to a fixed 16x16 array with skipping.

Notation: a tile is NR x NC. NR rows of A (activations, im2col rows / tokens),
NC columns of B (weights, output channels). A k-step is skipped when it is zero
across the NR activation rows OR across the NC weight columns, so a narrow NR
helps activation zeros and a narrow NC helps weight zeros.

Prior-art policies (modelled on this project's cycle model, not their hardware):
  fixed 16x16       TPU-like; the reference
  SPOTS-style       per layer, activation-narrow shapes only {4x64, 8x32, 16x16},
                    chosen by layer dimensions (dense cycles). SPOTS (TACO 2022)
                    switches tall vs several small arrays per layer from the
                    filter count; its narrow edge always faces the im2col side.
  ReDas-style       per layer, all five shapes, chosen by dense cycles: shape for
                    fit, no sparsity input (ReDas, IEEE TC 2024).
  one-sided+struct  activation-narrow shapes only, chosen by calibration skip
                    cycles: SPOTS's direction with our selection signal. The gap
                    to "ours" is what choosing the direction adds.
Ours:
  profile-guided    all five shapes, chosen by skip cycles on calibration inputs
  static rule       all five shapes, chosen with NO inputs (A2), from the weights
                    and the graph only:
                      1. W(s) = skip cycles with the weights' real zeros and
                         activations assumed dense -- exact from the weights.
                      2. take the shape with the lowest W(s), unless the
                         weights alone gain < 5% over 16x16 AND the layer's
                         input comes straight from a ReLU: then the activation
                         zeros decide, so take the activation-narrow shape with
                         the lowest W(s).
                    (First version forced activation-narrow on every ReLU
                    layer; it lost on pruned ResNet, where 90% weight pruning
                    outweighs ReLU zeros. Both versions are reported in §2.9.)
  oracle            best shape per layer on the held-out inputs themselves

Usage: python experiments/tile_shape_prior.py   (needs the models' weights; no images)
Writes results/tile_shape_vs_prior.csv and results/tile_shape_rule_layers.csv.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg            # noqa: E402
from tile_shape import SHAPES          # noqa: E402

ACT_NARROW = {(4, 64), (8, 32), (16, 16)}
WEIGHT_GAIN = 1.05   # weights-only gain over 16x16 above which the weight side decides


def relu_input(model, layer):
    """Does this layer's input come straight from a ReLU? (graph property)
    ResNet-50: every conv inside a bottleneck stage, including the downsample
    (it reads the block input, which is a ReLU output); not the stem conv (the
    image) or fc (average pooling of ReLU outputs leaves almost no zeros).
    BERT: never (LayerNorm / GELU outputs)."""
    return model.startswith("resnet") and layer.startswith("layer")


def weight_only_cycles(b_nz, M, NR, NC):
    """Skip cycles for an NR x NC tile with the real weight zeros and dense activations."""
    B = tg._pad_rows(b_nz, NC)
    K = B.shape[1]
    b_t = B.reshape(-1, NC, K).any(axis=1)
    n_ti, n_tj = -(-M // NR), b_t.shape[0]
    return float(n_ti * b_t.sum()) + n_ti * n_tj * (NR + NC)


def static_W(d):
    """W(s) for every (model, layer, shape) in d, from the models' weights."""
    import torch.nn as nn
    from profiler.workload_profiler import _operand_b as ob
    want = set(d.model)
    gens = list(tg.resnet_models()) + list(tg.bert_models())
    rows = []
    for name, model in gens:
        if name not in want:
            continue
        mods = dict(model.named_modules())
        x = d[d.model == name].drop_duplicates("layer")
        for _, r in x.iterrows():
            m = mods[r.layer]
            assert isinstance(m, (nn.Conv2d, nn.Linear))
            b_nz = (ob(m).float().t() != 0).numpy()
            for NR, NC in SHAPES:
                rows.append(dict(model=name, layer=r.layer, NR=NR, NC=NC,
                                 W=weight_only_cycles(b_nz, int(r.M), NR, NC)))
        del model
    return pd.DataFrame(rows)


def static_rule(g, tau=WEIGHT_GAIN):
    """A2 static rule for one layer's rows g (one per shape): no inputs used."""
    best = g.loc[[g.W.idxmin()]]
    gain = g[(g.NR == 16) & (g.NC == 16)].W.iloc[0] / best.W.iloc[0]
    if g.relu.iloc[0] and gain < tau:          # weights give little: let ReLU zeros decide
        return pick(g, "W", ACT_NARROW)
    return best


def pick(y, key, allowed=None):
    """Per layer, the row minimising `key` among `allowed` shapes."""
    if allowed is not None:
        y = y[[(a, b) in allowed for a, b in zip(y.NR, y.NC)]]
    return y.loc[y.groupby("layer")[key].idxmin()]


def main():
    d = pd.read_csv(os.path.join(tg.RESULTS, "tile_shape.csv"))
    d = d[d.kind == "virtual"]
    W = static_W(d)
    out, layers = [], []
    for m, x in d.groupby("model"):
        orig = x[x.variant == "original"].merge(W, on=["model", "layer", "NR", "NC"])
        ref = orig[(orig.NR == 16) & (orig.NC == 16)].skip.sum()
        relu = orig.layer.map(lambda l: relu_input(m, l))
        orig = orig.assign(relu=relu)
        rule = pd.concat([static_rule(g) for _, g in orig.groupby("layer")])
        pol = {
            "fixed_16x16": orig[(orig.NR == 16) & (orig.NC == 16)],
            "spots_style": pick(orig, "cal_dense", ACT_NARROW),
            "redas_style": pick(orig, "cal_dense"),
            "one_sided_struct": pick(orig, "cal_skip", ACT_NARROW),
            "ours_static_rule": rule,
            "ours_profiled": pick(orig, "cal_skip"),
            "oracle": pick(orig, "skip"),
        }
        ws = x[x.variant == "wshared"]
        pol["ours_profiled_regrouped"] = pick(ws, "cal_skip")
        pol["oracle_regrouped"] = pick(ws, "skip")
        row = dict(model=m)
        for k, p in pol.items():
            row[k] = ref / p.skip.sum()
        orc = pol["oracle"].set_index("layer")
        for k in ("ours_static_rule", "ours_profiled", "redas_style", "spots_style"):
            p = pol[k].set_index("layer")
            row[f"{k}_match"] = float(((p.NR == orc.NR) & (p.NC == orc.NC)).mean())
        out.append(row)
        for k in ("ours_static_rule", "ours_profiled", "oracle", "redas_style"):
            for _, r in pol[k].iterrows():
                layers.append(dict(model=m, policy=k, layer=r.layer, shape=f"{r.NR}x{r.NC}",
                                   relu_input=relu_input(m, r.layer)))
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(tg.RESULTS, "tile_shape_vs_prior.csv"), index=False)
    pd.DataFrame(layers).to_csv(os.path.join(tg.RESULTS, "tile_shape_rule_layers.csv"), index=False)

    cols = ["fixed_16x16", "spots_style", "redas_style", "one_sided_struct",
            "ours_static_rule", "ours_profiled", "oracle", "ours_profiled_regrouped",
            "oracle_regrouped"]
    print("Speedup over fixed 16x16 with skipping (held-out inputs, 256 PEs)\n")
    print(f"{'model':18s}" + "".join(f"{c[:14]:>15s}" for c in cols))
    for _, r in s.iterrows():
        print(f"{r.model:18s}" + "".join(f"{r[c]:15.3f}" for c in cols))
    print("\nShare of layers where the policy picks the held-out oracle's shape")
    for _, r in s.iterrows():
        print(f"  {r.model:18s} static rule {r.ours_static_rule_match:5.1%}   profiled "
              f"{r.ours_profiled_match:5.1%}   ReDas-style {r.redas_style_match:5.1%}   "
              f"SPOTS-style {r.spots_style_match:5.1%}")


if __name__ == "__main__":
    main()
