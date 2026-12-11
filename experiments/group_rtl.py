"""Idea 4: grouped skipping (VERSAACCEL_GROUP) checked and measured on the RTL.

With -DVERSAACCEL_GROUP the 16x16 array splits one tile edge into two groups of 8
that follow their own k-schedules (tile_shape 1: A's rows, 2: B's columns). A step
is skipped by a group when its 8 rows of A (8 columns of B) are all zero there,
instead of all 16. Each group is a physical half-array (the reshape cut), so the
accounting per output tile is

    skip, grouped = max(live steps of group 0, of group 1) + span_r + span_c

with span 8 + 16 (rows grouped) or 16 + 8 (columns grouped); the square tile is
live + 16 + 16 as before, and the dense cost is unchanged.

Part 1: random sparse GEMMs, three modes -- every output correct, and RTL cycles =
accounting + one fixed offset per mode, the same offset as the square tile's.
Part 2: real slices of ResNet-50 / BERT layers (dense and 90%-pruned), three modes
-- the measured saving from grouping, and the edge the zeros favour.

Part 3 (--big): the small slices above are fill-dominated (K = 8, 16), so most of
grouping's gain there is the half-array's shorter fill. With enlarged simulation
buffers (amortise_rtl.py's package) and K = 32, per-tile fill and fill paid once per
GEMM (VERSAACCEL_AMORTISE, groups in lockstep), on real pruned slices -- the skipping
gain itself.

Usage: python experiments/group_rtl.py [--big]     (~5 min; --big ~15 min; needs iverilog)
Writes results/group_rtl.csv (--big: results/group_rtl_big.csv).
"""
import os, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                    # noqa: E402
from regroup_rtl import write_hex, quantise, capture_values, RTL, LAYERS  # noqa: E402

NR = NC = 16
MODES = {0: "square", 1: "rows grouped", 2: "cols grouped"}
GEOMS = [(32, 8, 64), (16, 16, 32)]               # (M, K, P), fit IBUF 256 / WBUF 512


def accounting(A, B, mode):
    """(dense, skip) cycles of the logical 16x16 tiles; skip with grouping."""
    a = tg._pad_rows(A != 0, NR)                  # (Mp, K)
    b = tg._pad_rows(B.T != 0, NC)                # (Pp, K)
    K = a.shape[1]
    ti, tj = a.shape[0] // NR, b.shape[0] // NC
    n = ti * tj
    dense = n * (K + NR + NC - 1)
    if mode == 0:
        ag = a.reshape(ti, 1, NR, K).any(axis=2)
        bg = b.reshape(tj, 1, NC, K).any(axis=2)
        sr, sc = NR, NC
    elif mode == 1:
        ag = a.reshape(ti, 2, NR // 2, K).any(axis=2)
        bg = b.reshape(tj, 1, NC, K).any(axis=2)
        sr, sc = NR // 2, NC
    else:
        ag = a.reshape(ti, 1, NR, K).any(axis=2)
        bg = b.reshape(tj, 2, NC // 2, K).any(axis=2)
        sr, sc = NR, NC // 2
    # live[i, j, ga, gb] = steps live for group (ga, gb) of tile (i, j)
    live = np.einsum("iak,jbk->ijab", ag.astype(np.int64), bg.astype(np.int64))
    return dense, float(live.reshape(ti, tj, -1).max(axis=2).sum() + n * (sr + sc))


def build(tmp, M, K, P, flags=("-DVERSAACCEL_GROUP",), pkg=None):
    exe = os.path.join(tmp, f"tb_{M}_{K}_{P}_{len(flags)}{'_big' if pkg else ''}")
    srcs = sorted(os.path.join(RTL, "versaaccel_rtl", f)
                  for f in os.listdir(os.path.join(RTL, "versaaccel_rtl")) if f.endswith(".sv"))
    subprocess.run(["iverilog", "-g2012", *flags, "-o", exe,
                    f'-DCPE_WEIGHT_DIR="{RTL}/weights"', f"-DRG_M={M}", f"-DRG_K={K}", f"-DRG_P={P}",
                    pkg or os.path.join(RTL, "common", "versaaccel_pkg.sv"), *srcs,
                    os.path.join(RTL, "testbenches", "tb_regroup.sv")],
                   check=True, capture_output=True)
    return exe


def run(exe, tmp, A, B, mode):
    fa, fb = os.path.join(tmp, "a.hex"), os.path.join(tmp, "b.hex")
    write_hex(fa, A); write_hex(fb, B)
    out = subprocess.run(["vvp", "-n", exe, f"+A={fa}", f"+B={fb}", f"+SHAPE={mode}"],
                         capture_output=True, text=True, check=True).stdout
    return tuple(map(int, [l for l in out.splitlines() if l.startswith("RESULT")][0].split()[1:]))


def main():
    import pandas as pd
    rng = np.random.default_rng(44)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        exes = {g: build(tmp, *g) for g in GEOMS}
        print("=== Part 1: random sparse GEMMs (correctness + accounting) ===")
        for g in GEOMS:
            M, K, P = g
            for mode, name in MODES.items():
                seen, checks = set(), 0
                for _ in range(10):
                    da, db = rng.choice([0.0, 0.5, 0.8, 0.95], size=2)
                    A = rng.integers(-9, 10, (M, K)); A[rng.random(A.shape) < da] = 0
                    B = rng.integers(-9, 10, (K, P)); B[rng.random(B.shape) < db] = 0
                    # structured zeros too: whole 8-row / 8-column blocks per k
                    if rng.random() < 0.5:
                        for k in range(K):
                            for r0 in range(0, M, 8):
                                if rng.random() < 0.4: A[r0:r0 + 8, k] = 0
                            for c0 in range(0, P, 8):
                                if rng.random() < 0.4: B[k, c0:c0 + 8] = 0
                    c_off, c_on, ch, err = run(exes[g], tmp, A, B, mode)
                    d, s = accounting(A, B, mode)
                    seen.add((c_off - int(d), c_on - int(s), err)); checks += ch
                print(f"  A{M}x{K} B{K}x{P}  {name:12s}  (RTL-acct off, on, errors) {sorted(seen)}"
                      f"   {checks:,} checks")
                rows.append(dict(part="random", M=M, K=K, P=P, mode=name, offsets=str(sorted(seen)),
                                 checks=checks))
        print("\n=== Part 2: real layer slices, measured compute cycles per mode (skip on) ===")
        want = dict(LAYERS)
        want["resnet50_dense"] = want["resnet50_pruned90"]
        img, txt = tg.resnet_inputs(1)[0], tg.bert_inputs(1)[0]
        models = {n: m for gen in (tg.resnet_models(), tg.bert_models())
                  for n, m in gen if n in want}
        for mname, lnames in want.items():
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
                        for mode in MODES:
                            c_off, c_on, ch, err = run(exes[g], tmp, A, B, mode)
                            d, s = accounting(A, B, mode)
                            rec[f"on_{mode}"], rec[f"off_{mode}"], rec[f"err_{mode}"] = c_on, c_off, err
                            rec[f"acct_{mode}"] = s
                            rec[f"exact_{mode}"] = (c_on - s == c_off - d)
                        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(tg.RESULTS, "group_rtl.csv"), index=False)
    r = d[d.part == "real"]
    print(f"  slices: {len(r)}   output errors: {int(r[[f'err_{m}' for m in MODES]].sum().sum())}"
          f"   accounting exact (same offset off/on) in every run: "
          f"{bool(r[[f'exact_{m}' for m in MODES]].all().all())}")
    for mname, x in r.groupby("model"):
        off, sq = x.off_0.sum(), x.on_0.sum()
        rr, cc = x.on_1.sum(), x.on_2.sum()
        best = np.minimum(x.on_1, x.on_2).sum()
        print(f"  {mname:18s} cycles: dense {off}  square skip {sq} ({1 - sq / off:5.1%} saved)"
              f"  rows grouped {rr} ({1 - rr / off:5.1%})  cols grouped {cc} ({1 - cc / off:5.1%})"
              f"  best edge per slice {best} -> {sq / best:.3f}x over square skip")


def big():
    """Part 3: K = 32 real slices, per-tile fill and amortised fill, three modes."""
    import pandas as pd
    from amortise_rtl import big_package
    geoms = {"resnet50_pruned90": (128, 32, 128), "bert_pruned90": (32, 32, 128),
             "resnet50_dense": (128, 32, 128)}
    want = {m: LAYERS["resnet50_pruned90" if m.startswith("resnet") else m] for m in geoms}
    builds = {"pertile": ("-DVERSAACCEL_GROUP",),
              "amortise": ("-DVERSAACCEL_GROUP", "-DVERSAACCEL_AMORTISE")}
    rng = np.random.default_rng(45)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        pkg = big_package(tmp)
        img, txt = tg.resnet_inputs(1)[0], tg.bert_inputs(1)[0]
        models = {n: m for gen in (tg.resnet_models(), tg.bert_models()) for n, m in gen if n in want}
        for mname, lnames in want.items():
            M0, K0, P0 = geoms[mname]
            cache = {}
            call = (lambda m, x: m(x)) if mname.startswith("resnet") else (lambda m, x: m(**x))
            ops = capture_values(models[mname], set(lnames),
                                 img if mname.startswith("resnet") else txt, call)
            for ln in lnames:
                Af, Bf = ops[ln]
                # a slice no larger than the layer (layer1.0.conv1 has P = 64)
                M, K, P = min(M0, Af.shape[0]), min(K0, Af.shape[1]), min(P0, Bf.shape[1])
                if (M, K, P) not in cache:
                    cache[(M, K, P)] = {b: build(tmp, M, K, P, f, pkg) for b, f in builds.items()}
                exes = cache[(M, K, P)]
                for sl in range(2):
                    r0 = rng.integers(0, Af.shape[0] - M + 1)
                    k0 = rng.integers(0, Af.shape[1] - K + 1)
                    p0 = rng.integers(0, Bf.shape[1] - P + 1)
                    A = quantise(Af[r0:r0 + M, k0:k0 + K])
                    B = quantise(Bf[k0:k0 + K, p0:p0 + P])
                    rec = dict(model=mname, layer=ln, slice=sl, M=M, K=K, P=P)
                    for b, exe in exes.items():
                        for mode in MODES:
                            c_off, c_on, ch, err = run(exe, tmp, A, B, mode)
                            rec[f"{b}_{mode}_off"], rec[f"{b}_{mode}_on"] = c_off, c_on
                            rec[f"{b}_{mode}_err"] = err
                            if b == "pertile":
                                d, s = accounting(A, B, mode)
                                rec[f"pertile_{mode}_exact"] = (c_on - s == c_off - d)
                    rows.append(rec)
                print(f"  {mname} {ln} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(tg.RESULTS, "group_rtl_big.csv"), index=False)
    errs = int(d[[c for c in d if c.endswith("_err")]].sum().sum())
    exact = bool(d[[c for c in d if c.endswith("_exact")]].all().all())
    print(f"\n  slices {len(d)}  output errors {errs}  per-tile accounting exact {exact}")
    for m, x in d.groupby("model"):
        for b in builds:
            off = x[f"{b}_0_off"].sum()
            sq, rr, cc = (x[f"{b}_{k}_on"].sum() for k in MODES)
            best = np.minimum(x[f"{b}_1_on"], x[f"{b}_2_on"]).sum()
            print(f"  {m:18s} {b:8s} skip off {off}  square skip {1 - sq / off:6.1%}"
                  f"  rows grouped {1 - rr / off:6.1%}  cols grouped {1 - cc / off:6.1%}"
                  f"  best edge {sq / best:.3f}x over square skip")


if __name__ == "__main__":
    big() if "--big" in sys.argv else main()
