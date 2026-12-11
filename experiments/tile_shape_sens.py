"""C6: does the tile-shape result survive a bigger array and other pruning levels?

Sweeps
  --pes 256 | 1024     256: 4x64 .. 64x4 (ref 16x16); 1024: 8x128 .. 128x8 (ref 32x32)
  --prune 0.5,0.7,0.9  unstructured magnitude pruning, ResNet-50 and BERT
Policies (as tile_shape_policies.py, without bootstrap): SPOTS-style, ReDas-style,
static rule, profiled, oracle. Inputs: --n per model, first half calibrates.
The bandwidth-capped variant is tile_shape_bandwidth.py (§2.9, 1.1-1.5x).

Usage: python experiments/tile_shape_sens.py [--n 40]
Writes results/tile_shape_sens.csv.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                         # noqa: E402
from tile_shape import cycles_rect                 # noqa: E402
from tile_shape_prior import relu_input, weight_only_cycles, WEIGHT_GAIN  # noqa: E402

GRIDS = {256: [(4, 64), (8, 32), (16, 16), (32, 8), (64, 4)],
         1024: [(8, 128), (16, 64), (32, 32), (64, 16), (128, 8)]}


def models(prunes):
    from torchvision import models as tvm
    from transformers import BertModel
    sys.path.insert(0, os.path.join(tg.ROOT, "idea1_adaptaccel", "profiler"))
    from profile_resnet import apply_unstructured_pruning as pr_r
    from profile_bert import apply_unstructured_pruning as pr_b
    for p in prunes:
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2).eval()
        yield f"resnet50_pruned{int(p*100)}", "resnet", pr_r(m, p) if p else m
    for p in prunes:
        m = BertModel.from_pretrained("bert-base-uncased", attn_implementation="eager").eval()
        yield f"bert_pruned{int(p*100)}", "bert", pr_b(m, p) if p else m


def policies(x, shapes, model):
    """x: rows input, layer, s, dense, skip, W for one model and PE count."""
    inputs = np.sort(x.input.unique()); n_cal = len(inputs) // 2
    cal = x[x.input.isin(inputs[:n_cal])].groupby(["layer", "s"])[["dense", "skip"]].sum()
    held = x[x.input.isin(inputs[n_cal:])].groupby(["layer", "s"]).skip.sum()
    W = x.drop_duplicates(["layer", "s"]).set_index(["layer", "s"]).W
    sq = [i for i, (a, b) in enumerate(shapes) if a == b][0]
    act = [i for i, (a, b) in enumerate(shapes) if a <= b]
    layers = x.layer.unique()
    res = {}
    for p in ("spots_style", "redas_style", "static_rule", "profiled", "oracle"):
        tot = 0.0
        for l in layers:
            S = range(len(shapes))
            if p == "spots_style":
                c = min(act, key=lambda i: cal.loc[(l, i), "dense"])
            elif p == "redas_style":
                c = min(S, key=lambda i: cal.loc[(l, i), "dense"])
            elif p == "profiled":
                c = min(S, key=lambda i: cal.loc[(l, i), "skip"])
            elif p == "oracle":
                c = min(S, key=lambda i: held.loc[(l, i)])
            else:
                best = min(S, key=lambda i: W.loc[(l, i)])
                gain = W.loc[(l, sq)] / W.loc[(l, best)]
                c = (min(act, key=lambda i: W.loc[(l, i)])
                     if relu_input(model, l) and gain < WEIGHT_GAIN else best)
            tot += held.loc[(l, c)]
        res[p] = sum(held.loc[(l, sq)] for l in layers) / tot
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--prune", default="0.5,0.7,0.9")
    ap.add_argument("--pes", default="256,1024")
    args = ap.parse_args()
    prunes = [float(p) for p in args.prune.split(",")]
    pes = [int(p) for p in args.pes.split(",")]
    ins = {"resnet": (tg.resnet_inputs(args.n), lambda m, v: m(v)),
           "bert": (tg.bert_inputs(args.n), lambda m, v: m(**v))}
    out = []
    for name, fam, model in models(prunes):
        t = time.time()
        rows = []
        X, call = ins[fam]
        for i0 in range(0, len(X), 8):
            cap = tg.Capture(model)
            for v in X[i0:i0 + 8]:
                call(model, v)
            cap.close()
            for l, rec in cap.layers.items():
                B = rec["b_nz"]
                for pe in pes:
                    for s, (NR, NC) in enumerate(GRIDS[pe]):
                        W = weight_only_cycles(B, rec["a_nz"][0].shape[0], NR, NC)
                        for j, A in enumerate(rec["a_nz"]):
                            d, sk = cycles_rect(A, B, NR, NC)
                            rows.append((pe, i0 + j, l, s, d, sk, W))
            del cap
        df = pd.DataFrame(rows, columns=["pes", "input", "layer", "s", "dense", "skip", "W"])
        for pe in pes:
            r = policies(df[df.pes == pe], GRIDS[pe], name)
            out.append(dict(model=name, pes=pe, **r))
            print(f"  {name:20s} {pe:5d} PEs  " + "  ".join(f"{k} {v:.3f}" for k, v in r.items())
                  + f"   ({time.time()-t:.0f}s)", flush=True)
        del model
    pd.DataFrame(out).to_csv(os.path.join(tg.RESULTS, "tile_shape_sens.csv"), index=False)


if __name__ == "__main__":
    main()
