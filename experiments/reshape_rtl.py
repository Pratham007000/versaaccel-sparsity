"""B15: the reshapeable array (VERSAACCEL_RESHAPE) checked and measured on the RTL.

versaaccel_top built with -DVERSAACCEL_RESHAPE runs its 16x16 array as a
square, WIDE (8x32) or TALL (32x8) tile, by cutting the array at a midline
and injecting a second operand feed (section 2.9, B15). Each half is a
physical 8x16 or 16x8 systolic array, so the fill is span_r + span_c, not
NR + NC of the logical tile:

    dense  = n_tiles * (K + span_r + span_c - 1)
    skip   = active steps + n_tiles * (span_r + span_c)

with tiles of tile_r x tile_c and the skip mask taken over the logical tile.

Part 1: random sparse GEMMs at all three shapes -- every output correct, and
RTL cycles = accounting + one fixed offset in both modes.
Part 2: real slices of pruned ResNet-50 / BERT layers through all three shapes
-- measured compute cycles per shape, i.e. the section 2.9 gain on the RTL.

Usage: python experiments/reshape_rtl.py [--tall-only]   (~5 min; needs iverilog)
Writes results/reshape_rtl.csv.
"""
import os, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                    # noqa: E402
from regroup_rtl import write_hex, quantise, capture_values, RTL, LAYERS  # noqa: E402

NR = NC = 16
SHAPES = {0: ("16x16", NR, NC, NR, NC),            # name, tile_r, tile_c, span_r, span_c
          1: ("8x32 wide", NR // 2, 2 * NC, NR // 2, NC),
          2: ("32x8 tall", 2 * NR, NC // 2, NR, NC // 2)}
GEOMS = [(32, 8, 64), (16, 16, 32)]               # (M, K, P), fit IBUF 256 / WBUF 512


def cycles_reshape(a_nz, b_nz, shape):
    """Accounting for the physical reshape: logical tile for the mask,
    physical half-array spans for the fill."""
    _, tr, tc, sr, sc = SHAPES[shape]
    A = tg._pad_rows(a_nz, tr)
    B = tg._pad_rows(b_nz, tc)
    K = A.shape[1]
    a_t = A.reshape(-1, tr, K).any(axis=1)
    b_t = B.reshape(-1, tc, K).any(axis=1)
    n = a_t.shape[0] * b_t.shape[0]
    active = float((a_t.sum(0).astype(np.float64) * b_t.sum(0)).sum())
    # monitor builds prime each tile's schedule in two cycles (versaaccel_top, SCHED2)
    return n * (K + sr + sc - 1), active + n * (sr + sc + (1 if MONITOR or SCHED2 else 0))


SCHED2 = "--sched2" in sys.argv     # batch 8: square + tall with the two-cycle prime, no monitor
TALL_ONLY = "--tall-only" in sys.argv or "--monitor" in sys.argv or SCHED2   # Rev 21: square + tall
MONITOR = "--monitor" in sys.argv   # Rev 22, idea 2: tile_shape = 3 (auto) checked against the accounting
if TALL_ONLY:
    SHAPES = {k: v for k, v in SHAPES.items() if k != 1}


def build(tmp, M, K, P):
    exe = os.path.join(tmp, f"tb_{M}_{K}_{P}")
    srcs = sorted(os.path.join(RTL, "versaaccel_rtl", f)
                  for f in os.listdir(os.path.join(RTL, "versaaccel_rtl")) if f.endswith(".sv"))
    flags = ["-DVERSAACCEL_RESHAPE_TALL" if TALL_ONLY else "-DVERSAACCEL_RESHAPE"]
    if MONITOR:
        flags.append("-DVERSAACCEL_MONITOR")
    if SCHED2:
        flags.append("-DVERSAACCEL_SCHED2")
    subprocess.run(["iverilog", "-g2012", *flags, "-o", exe,
                    f'-DCPE_WEIGHT_DIR="{RTL}/weights"', f"-DRG_M={M}", f"-DRG_K={K}", f"-DRG_P={P}",
                    os.path.join(RTL, "common", "versaaccel_pkg.sv"), *srcs,
                    os.path.join(RTL, "testbenches", "tb_regroup.sv")],
                   check=True, capture_output=True)
    return exe


def run(exe, tmp, A, B, shape):
    fa, fb = os.path.join(tmp, "a.hex"), os.path.join(tmp, "b.hex")
    write_hex(fa, A); write_hex(fb, B)
    out = subprocess.run(["vvp", "-n", exe, f"+A={fa}", f"+B={fb}", f"+SHAPE={shape}"],
                         capture_output=True, text=True, check=True).stdout
    c_off, c_on, checks, err = map(int, [l for l in out.splitlines()
                                         if l.startswith("RESULT")][0].split()[1:])
    if shape == 3:      # auto: also return the shapes the monitor chose (skip off, skip on)
        ch = {int(l.split()[1]): int(l.split()[2]) for l in out.splitlines() if l.startswith("MONITOR")}
        return c_off, c_on, checks, err, ch
    return c_off, c_on, checks, err


def monitor_main():
    """Idea 2: tile_shape = auto. For each slice, the monitor's choice must equal the
    cheaper shape by the cycle accounting, the output must be exact, and auto's cycles
    must equal the chosen shape's plus one fixed monitor overhead."""
    import pandas as pd
    rng = np.random.default_rng(23)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        exes = {g: build(tmp, *g) for g in GEOMS}
        img, txt = tg.resnet_inputs(1)[0], tg.bert_inputs(1)[0]
        models = {n: m for gen in (tg.resnet_models(), tg.bert_models())
                  for n, m in gen if n in LAYERS}
        cases = []
        for g in GEOMS:                                   # random operands, varied density
            M, K, P = g
            for _ in range(8):
                da, db = rng.choice([0.0, 0.5, 0.8, 0.95], size=2)
                A = rng.integers(-9, 10, (M, K)); A[rng.random(A.shape) < da] = 0
                B = rng.integers(-9, 10, (K, P)); B[rng.random(B.shape) < db] = 0
                cases.append(("random", "", g, A, B))
        for mname, lnames in LAYERS.items():               # real pruned slices
            call = (lambda m, x: m(x)) if mname.startswith("resnet") else (lambda m, x: m(**x))
            ops = capture_values(models[mname], set(lnames),
                                 img if mname.startswith("resnet") else txt, call)
            for ln in lnames:
                Af, Bf = ops[ln]
                for g in GEOMS:
                    M, K, P = g
                    r0 = rng.integers(0, Af.shape[0] - M + 1)
                    k0 = rng.integers(0, Af.shape[1] - K + 1)
                    p0 = rng.integers(0, Bf.shape[1] - P + 1)
                    cases.append((mname, ln, g, quantise(Af[r0:r0 + M, k0:k0 + K]),
                                  quantise(Bf[k0:k0 + K, p0:p0 + P])))
        for src, ln, g, A, B in cases:
            res = {s_: run(exes[g], tmp, A, B, s_) for s_ in (0, 2)}
            a_off, a_on, ch, err, chosen = run(exes[g], tmp, A, B, 3)
            acct = {s_: cycles_reshape(A != 0, B.T != 0, s_) for s_ in (0, 2)}
            rec = dict(source=src, layer=ln, M=g[0], K=g[1], P=g[2], errors=err + sum(r[3] for r in res.values()))
            for mode, i in (("off", 0), ("on", 1)):
                want = min((0, 2), key=lambda s_: (acct[s_][i], s_))
                got = chosen.get(i)
                auto = (a_off, a_on)[i]
                rec[f"{mode}_chosen"], rec[f"{mode}_best"] = got, want
                rec[f"{mode}_tie"] = acct[0][i] == acct[2][i]
                rec[f"{mode}_overhead"] = auto - (res[got][i] if got in res else 0)
                rec[f"{mode}_sq"], rec[f"{mode}_tall"], rec[f"{mode}_auto"] = res[0][i], res[2][i], auto
            rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(tg.RESULTS, "monitor_rtl.csv"), index=False)
    for mode in ("off", "on"):
        ok = ((d[f"{mode}_chosen"] == d[f"{mode}_best"]) | d[f"{mode}_tie"]).all()
        print(f"  skip {mode}: monitor choice == accounting argmin in {int(((d[f'{mode}_chosen'] == d[f'{mode}_best']) | d[f'{mode}_tie']).sum())}/{len(d)}"
              f" (ties counted as correct)   overheads seen: {sorted(d[f'{mode}_overhead'].unique().tolist())[:6]}")
    print(f"  cases: {len(d)}   output errors: {int(d.errors.sum())}")
    for src, x in d[d.source != "random"].groupby("source"):
        best_fixed = min(x.on_sq.sum(), x.on_tall.sum())
        print(f"  {src:18s} skip on: square {x.on_sq.sum()}  tall {x.on_tall.sum()}  auto {x.on_auto.sum()}"
              f"   auto vs square {x.on_sq.sum() / x.on_auto.sum():.3f}x, vs best fixed {best_fixed / x.on_auto.sum():.3f}x")


def main():
    if MONITOR:
        return monitor_main()
    import pandas as pd
    rng = np.random.default_rng(11)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        exes = {g: build(tmp, *g) for g in GEOMS}
        print("=== Part 1: random sparse GEMMs (correctness + accounting) ===")
        for g in GEOMS:
            M, K, P = g
            for shape, (name, *_rest) in SHAPES.items():
                seen = set(); checks = 0
                for _ in range(8):
                    da, db = rng.choice([0.0, 0.5, 0.8, 0.95], size=2)
                    A = rng.integers(-9, 10, (M, K)); A[rng.random(A.shape) < da] = 0
                    B = rng.integers(-9, 10, (K, P)); B[rng.random(B.shape) < db] = 0
                    c_off, c_on, ch, err = run(exes[g], tmp, A, B, shape)
                    d, s = cycles_reshape(A != 0, B.T != 0, shape)
                    seen.add((c_off - int(d), c_on - int(s), err)); checks += ch
                print(f"  A{M}x{K} B{K}x{P}  {name:9s}  (RTL-acct off, on, errors) {sorted(seen)}"
                      f"   {checks:,} checks")
                rows += [dict(part="random", M=M, K=K, P=P, shape=name, offsets=str(sorted(seen)),
                              checks=checks)]
        print("\n=== Part 2: real pruned-layer slices, measured compute cycles per shape ===")
        img, txt = tg.resnet_inputs(1)[0], tg.bert_inputs(1)[0]
        models = {n: m for gen in (tg.resnet_models(), tg.bert_models())
                  for n, m in gen if n in LAYERS}
        for mname, lnames in LAYERS.items():
            call = (lambda m, x: m(x)) if mname.startswith("resnet") else (lambda m, x: m(**x))
            ops = capture_values(models[mname], set(lnames),
                                 img if mname.startswith("resnet") else txt, call)
            for ln in lnames:
                Af, Bf = ops[ln]
                for g in GEOMS:
                    M, K, P = g
                    for sl in range(3):
                        r0 = rng.integers(0, Af.shape[0] - M + 1)
                        k0 = rng.integers(0, Af.shape[1] - K + 1)
                        p0 = rng.integers(0, Bf.shape[1] - P + 1)
                        A = quantise(Af[r0:r0 + M, k0:k0 + K])
                        B = quantise(Bf[k0:k0 + K, p0:p0 + P])
                        rec = dict(part="real", model=mname, layer=ln, M=M, K=K, P=P, slice=sl)
                        for shape, (name, *_rest) in SHAPES.items():
                            c_off, c_on, ch, err = run(exes[g], tmp, A, B, shape)
                            d, s = cycles_reshape(A != 0, B.T != 0, shape)
                            rec[f"on_{shape}"], rec[f"off_{shape}"] = c_on, c_off
                            rec[f"err_{shape}"] = err
                            rec[f"exact_{shape}"] = (c_on - s == c_off - d)
                        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(tg.RESULTS, "reshape_tall_sched2_rtl.csv" if SCHED2 else
                           "reshape_tall_rtl.csv" if TALL_ONLY else "reshape_rtl.csv"),
             index=False)
    r = d[d.part == "real"]
    print(f"  slices: {len(r)}   output errors: {int(r[[f'err_{s}' for s in SHAPES]].sum().sum())}"
          f"   accounting exact (same offset off/on) in every run: "
          f"{bool(r[[f'exact_{s}' for s in SHAPES]].all().all())}")
    for m, x in r.groupby("model"):
        base = x.on_0.sum()
        best = x[[f"on_{s}" for s in SHAPES]].min(axis=1).sum()
        wide = f"wide {base / x.on_1.sum():.3f}x   " if 1 in SHAPES else ""
        print(f"  {m:18s} measured skip-on compute cycles vs 16x16:  "
              f"{wide}tall {base / x.on_2.sum():.3f}x   "
              f"best per slice {base / best:.3f}x   ({len(x)} slices)")


if __name__ == "__main__":
    main()
