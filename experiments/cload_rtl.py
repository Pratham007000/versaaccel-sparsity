"""Idea 1: k-slice-compressed operand load (VERSAACCEL_CLOAD) checked and measured on the RTL.

The array skips a k-step when its k-slice is all zero (16 rows of A, 16 columns of B),
but an uncompressed load still transfers every one of those zeros. With
-DVERSAACCEL_CLOAD and +CLOAD=1 each operand arrives as, per 16 slices, one bitmap word
and then the elements of the nonzero slices only. Load accounting, one element per
cycle (the RTL's operand bus):

    uncompressed  M*K + K*P
    compressed    words + sum over nonzero slices of their element count
                  words = K * ceil(TJ/16)  (B)  +  TI * ceil(K/16)  (A)

Checks, per case: every output correct; load cycles = the accounting exactly; compute
cycles = the uncompressed run's with skipping on (the compressed load forces skipping).
Measures on real ResNet-50 / BERT slices the load saved and the end-to-end change
(load + compute) on this bus.

Usage: python experiments/cload_rtl.py     (~5 min; needs iverilog)
Writes results/cload_rtl.csv.
"""
import math, os, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                    # noqa: E402
from regroup_rtl import write_hex, quantise, capture_values, RTL, LAYERS  # noqa: E402

NR = NC = 16
GEOMS = [(32, 8, 64), (16, 16, 32)]               # (M, K, P), fit IBUF 256 / WBUF 512


def load_accounting(A, B):
    M, K = A.shape
    P = B.shape[1]
    ti, tj = math.ceil(M / NR), math.ceil(P / NC)
    words = K * math.ceil(tj / 16) + ti * math.ceil(K / 16)
    data = 0
    for k in range(K):
        for j in range(tj):
            s = B[k, j * NC:(j + 1) * NC]
            data += len(s) if np.any(s != 0) else 0
    for i in range(ti):
        for k in range(K):
            s = A[i * NR:(i + 1) * NR, k]
            data += len(s) if np.any(s != 0) else 0
    return M * K + K * P, words + data


def build(tmp, M, K, P):
    exe = os.path.join(tmp, f"tb_{M}_{K}_{P}")
    srcs = sorted(os.path.join(RTL, "versaaccel_rtl", f)
                  for f in os.listdir(os.path.join(RTL, "versaaccel_rtl")) if f.endswith(".sv"))
    subprocess.run(["iverilog", "-g2012", "-DVERSAACCEL_CLOAD", "-o", exe,
                    f'-DCPE_WEIGHT_DIR="{RTL}/weights"', f"-DRG_M={M}", f"-DRG_K={K}", f"-DRG_P={P}",
                    os.path.join(RTL, "common", "versaaccel_pkg.sv"), *srcs,
                    os.path.join(RTL, "testbenches", "tb_regroup.sv")],
                   check=True, capture_output=True)
    return exe


def run(exe, tmp, A, B, cload):
    fa, fb = os.path.join(tmp, "a.hex"), os.path.join(tmp, "b.hex")
    write_hex(fa, A); write_hex(fb, B)
    out = subprocess.run(["vvp", "-n", exe, f"+A={fa}", f"+B={fb}", f"+CLOAD={cload}"],
                         capture_output=True, text=True, check=True).stdout
    c_off, c_on, checks, err = map(int, [l for l in out.splitlines()
                                         if l.startswith("RESULT")][0].split()[1:])
    load = int([l for l in out.splitlines() if l.startswith("LOAD")][0].split()[1])
    return load, c_off, c_on, checks, err


def case(exe, tmp, A, B):
    l0, _, on0, ch0, e0 = run(exe, tmp, A, B, 0)
    l1, off1, on1, ch1, e1 = run(exe, tmp, A, B, 1)
    u, c = load_accounting(A, B)
    return dict(load_plain=l0, load_cmp=l1, acct_plain=u, acct_cmp=c, compute_skip=on0,
                compute_cmp=on1, compute_cmp_skipoff=off1, checks=ch0 + ch1, errors=e0 + e1)


def main():
    import pandas as pd
    rng = np.random.default_rng(101)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        exes = {g: build(tmp, *g) for g in GEOMS}
        print("=== Part 1: random sparse GEMMs (correctness + load accounting) ===")
        for g in GEOMS:
            M, K, P = g
            for _ in range(12):
                da, db = rng.choice([0.0, 0.5, 0.8, 0.95, 1.0], size=2)
                A = rng.integers(-9, 10, (M, K)); A[rng.random(A.shape) < da] = 0
                B = rng.integers(-9, 10, (K, P)); B[rng.random(B.shape) < db] = 0
                if rng.random() < 0.5:                    # whole zero slices
                    for k in range(K):
                        for r0 in range(0, M, NR):
                            if rng.random() < 0.4: A[r0:r0 + NR, k] = 0
                        for c0 in range(0, P, NC):
                            if rng.random() < 0.4: B[k, c0:c0 + NC] = 0
                rows.append(dict(part="random", M=M, K=K, P=P, **case(exes[g], tmp, A, B)))
        r = pd.DataFrame(rows)
        print(f"  cases {len(r)}  checks {r.checks.sum():,}  output errors {r.errors.sum()}"
              f"  load: plain = M*K+K*P {bool((r.load_plain == r.acct_plain).all())},"
              f" compressed = accounting {bool((r.load_cmp == r.acct_cmp).all())}"
              f"  compute = uncompressed skip-on {bool((r.compute_cmp == r.compute_skip).all())}"
              f" (also with skip_en low {bool((r.compute_cmp_skipoff == r.compute_skip).all())})")

        print("\n=== Part 2: real layer slices ===")
        want = dict(LAYERS)
        want["resnet50_dense"] = want["resnet50_pruned90"]
        want["bert_dense"] = want["bert_pruned90"]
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
                        rows.append(dict(part="real", model=mname, layer=ln, M=M, K=K, P=P, slice=sl,
                                         **case(exes[g], tmp, A, B)))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(tg.RESULTS, "cload_rtl.csv"), index=False)
    r = d[d.part == "real"]
    print(f"  slices {len(r)}  output errors {int(r.errors.sum())}"
          f"  load = accounting in every slice {bool((r.load_cmp == r.acct_cmp).all())}"
          f"  compute unchanged {bool((r.compute_cmp == r.compute_skip).all())}")
    for m, x in r.groupby("model"):
        lp, lc = x.load_plain.sum(), x.load_cmp.sum()
        tp, tc = (x.load_plain + x.compute_skip).sum(), (x.load_cmp + x.compute_cmp).sum()
        print(f"  {m:18s} load {lp} -> {lc} ({1 - lc / lp:5.1%} saved)"
              f"   load + compute {tp} -> {tc}  ({tp / tc:.3f}x end to end, 1 element/cycle)")


if __name__ == "__main__":
    main()
