"""Idea 3: a structure-aware skip term for the cost model, from two measured statistics.

A shared-operand array skips a k-step only when the operand slice across a whole tile
edge of T rows is zero. The cost model's "rtl" term (base_simulator/cost_model.py)
needs that skippable fraction f at the array's own T. Measured once, it is exact for
that T only; without it the model falls back to independent zeros, f = s^T, which
section 2.5 found is 14-29x too low on real ReLU activations.

Here f(T) is modelled by letting the zero probability of a k-column vary from column
to column -- some channels are almost always zero (dead ReLUs, pruned rows), others
almost never -- as a Beta(a, b) distribution over columns. Then the chance that T
rows of one column are all zero is

    f(T) = E[p^T] = B(a + T, b) / B(a, b)                 (beta-binomial)

which has two parameters, so two measured points pin it down. They are fitted per
layer at T = 4 and T = 16 (16 is what the traces already record) and used to predict
T = 8, 32, 64. Baselines:
    iid      f(T) = f16^(T/16)    -- one size measured, zeros independent
    nearest  f(T) = f at the nearest measured size (4 or 16)
Each prediction is turned into skip cycles with the RTL's accounting --
skip = dense * (1 - f * K / (K + 2T)) -- and compared with the measured skip cycles,
which the RTL reproduces exactly (sections 2.7, 7.7). Work-weighted.

Usage: python experiments/structure_cost_model.py
Writes results/structure_cost_model.csv.
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import betaln

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIT, PRED = (4, 16), (8, 32, 64)


def beta_f(T, a, b):
    return np.exp(betaln(a + T, b) - betaln(a, b))


def fit_beta(f4, f16):
    """(a, b) with beta_f(4) = f4, beta_f(16) = f16; log-parametrised, both > 0."""
    if f16 <= 0 or f4 <= 0:
        return None
    def r(x):
        a, b = np.exp(x)
        return [np.log(beta_f(4, a, b)) - np.log(f4), np.log(beta_f(16, a, b)) - np.log(f16)]
    best = None
    for x0 in ([0.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [-3.0, -3.0]):
        s = least_squares(r, x0, bounds=([-12, -12], [12, 12]))
        if best is None or s.cost < best.cost:
            best = s
    return np.exp(best.x)


def main():
    d = pd.read_csv(os.path.join(RES, "tile_geometry_height.csv"))
    d = d[d.variant == "original"]
    d = d.groupby(["model", "layer", "T"], as_index=False).agg(
        f=("skippable", "mean"), K=("K", "first"), work=("work", "first"),
        dense=("dense_cycles", "mean"), skip=("skip_cycles", "mean"))
    rows = []
    for (m, l), x in d.groupby(["model", "layer"]):
        x = x.set_index("T")
        if not all(t in x.index for t in FIT + PRED):
            continue
        f4, f16 = x.loc[4, "f"], x.loc[16, "f"]
        ab = fit_beta(f4, f16) if f16 < f4 else None   # needs f falling with T
        for T in PRED:
            r = x.loc[T]
            preds = {"iid": f16 ** (T / 16) if f16 > 0 else 0.0,
                     "nearest": f4 if T < 10 else f16,
                     "beta": beta_f(T, *ab) if ab is not None else (f16 if T > 16 else f4)}
            rec = dict(model=m, layer=l, T=T, K=r.K, work=r.work, f_true=r.f,
                       skip_true=r.skip, dense=r.dense)
            for k, f in preds.items():
                rec[f"f_{k}"] = f
                rec[f"skip_{k}"] = r.dense * (1 - f * r.K / (r.K + 2 * T))
            rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "structure_cost_model.csv"), index=False)
    print("Skippable fraction f(T) predicted from T = 4 and T = 16; error in skip cycles vs measured")
    print("(the RTL equals the measured accounting). Work-weighted over layers.\n")
    fam = t.model.str.split("_").str[0]
    for (fm, T), x in t.groupby([fam, "T"]):
        w = x.work / x.work.sum()
        line = f"  {fm:9s} T={T:2d}  f measured {np.average(x.f_true, weights=w):6.3f}"
        for k in ("iid", "nearest", "beta"):
            fe = np.average(x[f"f_{k}"], weights=w)
            ce = np.average(np.abs(x[f"skip_{k}"] - x.skip_true) / x.skip_true, weights=w)
            se = (x.dense.sum() - x[f"skip_{k}"].sum()) / max(x.dense.sum() - x.skip_true.sum(), 1)
            line += f" | {k:7s} f {fe:6.3f} cyc err {ce:6.2%} saving x{se:5.2f}"
        print(line)
    print("\n  'saving xN' = predicted saving / measured saving (1.00 = exact)")


if __name__ == "__main__":
    main()
