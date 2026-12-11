"""Go / no-go numbers for the proposed ideas 1, 4 and 5 (Rev 22, "Proposed Next Work").

Idea 1 -- skip the load. Activations (and pruned weights) stored in a format whose
  unit is the array's skip unit: a k-slice of 16 rows of A (16 columns of B). An
  all-zero slice is never transferred; a 1-bit-per-slice bitmap is. From the shipped
  traces (a_kslice_zero, w_kslice_zero per layer). Per layer, time = max(load, compute)
  for an operand bus of W elements/cycle (the RTL's is 1), compute = the amortised skip
  compute of section 7.13 (tiles x live steps). Reports the load saved and the
  end-to-end speedup it buys, work-weighted.

Idea 4 -- grouped skipping. Each 16-row tile edge split into groups of g rows with
  their own k-schedule; B's 16-column edge unchanged. On real operands (the B13
  slices' layers, full matrices), per output tile:
      time = max over groups of (live steps of that group)   [+ fill]
  The max is the cost of groups waiting for each other at the tile's end -- the
  imbalance that limits per-row skipping in the literature (IBM US11669489, Sense).
  g = 16 is today's design. Also reports the B-operand bandwidth multiplier, 16/g.

Idea 5 -- causal attention. Share of OPT-125m MACs in the attention GEMMs at a
  sequence length L, and the fraction of the P.V GEMM's k-steps that a causal mask
  makes exactly zero for a 16-row tile (analytic).

Usage: python experiments/novelty_gonogo.py [--skip-4]     (~5 min with idea 4)
Writes results/novelty_gonogo_{load,group,attention}.csv.
"""
import glob, math, os, sys
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "experiments"))
DATA = os.path.join(REPO, "idea1_adaptaccel", "profiling_data")
RES = os.path.join(REPO, "results")
NR = NC = 16
FILL = NR + NC - 2


def idea1():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "*_traces.csv"))):
        name = os.path.basename(f).replace("_traces.csv", "")
        if not name.startswith(("resnet50_", "bert_")):
            continue
        d = pd.read_csv(f)
        g = d.groupby("layer_name").agg(M=("M", "first"), K=("K", "first"), P=("P", "first"),
                                        fa=("a_kslice_zero", "mean"), fb=("w_kslice_zero", "mean"),
                                        f=("skippable_frac", "mean"))
        A, B = g.M * g.K, g.K * g.P
        tiles = np.ceil(g.M / NR) * np.ceil(g.P / NC)
        comp = tiles * np.maximum(g.K * (1 - g.f), 1) + FILL          # amortised skip compute
        bitmap = (A / NR + B / NC) / 16                                # 1 bit per slice, 16-bit words
        for W in (1, 16, 32):
            load0 = (A + B) / W
            load1 = (A * (1 - g.fa) + B * (1 - g.fb) + bitmap) / W
            t0, t1 = np.maximum(load0, comp), np.maximum(load1, comp)
            rows.append(dict(workload=name, bus=W,
                             a_load_saved=float((A * g.fa).sum() / A.sum()),
                             b_load_saved=float((B * g.fb).sum() / B.sum()),
                             load_saved=float(1 - load1.sum() / load0.sum()),
                             load_bound_layers=float((load0 > comp).mean()),
                             speedup=float(t0.sum() / t1.sum())))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "novelty_gonogo_load.csv"), index=False)
    print("\n=== Idea 1: skip the load (k-slice-aligned compression) ===")
    print("  bus = operand elements per cycle (the RTL's is 1); speedup = time with max(load, compute)")
    for W, x in t.groupby("bus"):
        print(f"\n  bus {W}:")
        for _, r in x.iterrows():
            print(f"    {r.workload:20s} A load saved {r.a_load_saved:6.1%}  B {r.b_load_saved:6.1%}"
                  f"  total {r.load_saved:6.1%}  load-bound layers {r.load_bound_layers:5.0%}"
                  f"  speedup {r.speedup:.3f}x")
    return t


def idea4():
    import tile_geometry as tg
    from regroup_rtl import quantise, capture_values, LAYERS
    img, txt = tg.resnet_inputs(1)[0], tg.bert_inputs(1)[0]
    want = dict(LAYERS)
    want["resnet50_dense"] = want["resnet50_pruned90"]
    want["bert_dense"] = want["bert_pruned90"]
    models = {n: m for gen in (tg.resnet_models(), tg.bert_models()) for n, m in gen if n in want}
    rows = []
    for mname, lnames in want.items():
        call = (lambda m, x: m(x)) if mname.startswith("resnet") else (lambda m, x: m(**x))
        ops = capture_values(models[mname], set(lnames), img if mname.startswith("resnet") else txt, call)
        for ln in lnames:
            Af, Bf = ops[ln]
            a = quantise(Af) != 0
            b = quantise(Bf) != 0
            M, K = a.shape
            P = b.shape[1]
            Mp, Pp = math.ceil(M / NR) * NR, math.ceil(P / NC) * NC
            a = np.pad(a, ((0, Mp - M), (0, 0)))
            b = np.pad(b, ((0, 0), (0, Pp - P)))
            bt = b.reshape(K, Pp // NC, NC).any(axis=2).astype(np.int32)          # (K, Tj)
            dense = (Mp // NR) * (Pp // NC) * (K + FILL + 1)
            at = a.reshape(Mp // NR, NR, K).any(axis=1).astype(np.int32)          # (Ti, K)
            for gsz in (16, 8, 4, 2, 1):
                bg = b.reshape(K, Pp // NC, NC // gsz, gsz).any(axis=3).astype(np.int32)  # (K, Tj, G)
                liveb = np.einsum("ik,kjg->ijg", at, bg)
                wb = liveb.max(axis=2)
                rows_b = float(wb.sum() + wb.size * (FILL + 1))
                ag = a.reshape(Mp // NR, NR // gsz, gsz, K).any(axis=2).astype(np.int32)  # (Ti, G, K)
                live = np.einsum("igk,kj->igj", ag, bt)                                     # (Ti, G, Tj)
                worst = live.max(axis=1)                                                     # groups wait
                mean = live.mean(axis=1)                                                     # no waiting
                rows.append(dict(model=mname, layer=ln, M=M, K=K, P=P, group=gsz,
                                 per_tile=float(worst.sum() + worst.size * (FILL + 1)),
                                 per_tile_nowait=float(mean.sum() + mean.size * (FILL + 1)),
                                 amortised=float(worst.sum()), amortised_nowait=float(mean.sum()),
                                 dense=float(dense), dense_steps=float(worst.size * K),
                                 per_tile_bgroup=rows_b))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "novelty_gonogo_group.csv"), index=False)
    print("\n=== Idea 4: grouped skipping (groups of g rows, own k-schedule; B edge stays 16) ===")
    print("  saving = 1 - cycles / dense cycles; 'wait' = tile ends when its slowest group does")
    for m, x in t.groupby("model"):
        s = x.groupby("group")[["per_tile", "per_tile_nowait", "amortised", "amortised_nowait",
                                "dense", "dense_steps", "per_tile_bgroup"]].sum()
        print(f"\n  {m}:")
        for gsz in (16, 8, 4, 2, 1):
            r = s.loc[gsz]
            print(f"    g={gsz:2d}  per-tile fill: saving {1 - r.per_tile / r.dense:6.1%}"
                  f" (no-wait bound {1 - r.per_tile_nowait / r.dense:6.1%})   fill amortised: saving"
                  f" {1 - r.amortised / r.dense_steps:6.1%} (no-wait {1 - r.amortised_nowait / r.dense_steps:6.1%})"
                  f"   B bandwidth x{16 // gsz}   | grouping B's columns instead: saving {1 - r.per_tile_bgroup / r.dense:6.1%}")
    return t


def idea5():
    rows = []
    d, ff, n_layers = 768, 3072, 12
    for L in (32, 64, 128, 512, 2048):
        linear = n_layers * L * (4 * d * d + 2 * d * ff)
        attn = n_layers * 2 * L * L * d                    # QK^T and P.V
        tiles = math.ceil(L / NR)
        # P.V: rows i of P (a 16-row tile t) are zero for k > i: k-steps beyond the tile's
        # last row are all-zero across its 16 rows.
        zero = sum(max(0, L - (t + 1) * NR) for t in range(tiles)) / (tiles * L)
        rows.append(dict(L=L, attention_share=attn / (attn + linear), pv_kslices_zero=zero,
                         qk_tiles_above_diag=(tiles * (tiles - 1) / 2) / (tiles * tiles)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "novelty_gonogo_attention.csv"), index=False)
    print("\n=== Idea 5: causal attention in OPT-125m ===")
    for _, r in t.iterrows():
        gain = r.attention_share * 0.5 * (r.pv_kslices_zero + r.qk_tiles_above_diag)
        print(f"  L={int(r.L):5d}  attention = {r.attention_share:6.1%} of MACs;  P.V k-slices exactly zero"
              f" {r.pv_kslices_zero:5.1%};  QK^T tiles above the diagonal {r.qk_tiles_above_diag:5.1%}"
              f"  -> at most ~{gain:5.1%} of all MACs")
    return t


if __name__ == "__main__":
    if "--only-4" not in sys.argv:
        idea1()
    if "--skip-4" not in sys.argv:
        idea4()
    if "--only-4" not in sys.argv:
        idea5()
