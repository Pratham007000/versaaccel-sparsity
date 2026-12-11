"""C1: whole-model energy of each tile-shape policy, from a two-term model
calibrated on the Genus power runs.

    E = e_cyc * cycles + e_mac * (non-zero products)

e_cyc is everything paid per array cycle whatever the data (clock tree, gated and
ungated flops, control, the fill); e_mac is the extra paid per product whose two
operands are both non-zero (multiplier and adder toggling). Each build gets its own
pair, least-squares fitted to its skip-on compute-window power runs from Genus
batch 12 (results/genus_batch12_power.csv; ResNet-50 layer3.2.conv1 operands,
dense and 90% pruned, two GEMM geometries g1 32x8x64 and g2 16x16x32):

  fixed 16x16   AMORTISE build, clock gated (4 windows)
  reshapeable   AMORTISE + RESHAPE (square / 8x32 / 32x8), clock gated (12 windows,
                all three shapes)

The fit error on every window and the error when one geometry is held out
(checklist C2) go to results/energy_model_fit.csv.

Cycles per policy come from tile_shape_policies.py's data; non-zero products are
counted from the same captured operands (independent of the shape).

Limits, stated wherever these numbers are used: in every window the cycle count is
set by draining the M x P outputs, not by K, so skipping changes cycles by only
2-6 and the two terms are not well separated; see energy_model_fit.csv for the error. Energy of loading operands from DRAM/SRAM is
not in it (the compute window excludes it).

Usage: python experiments/energy_model.py
Writes results/energy_model_params.csv and results/energy_model_policies.csv.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                     # noqa: E402
from regroup_rtl import quantise, capture_values               # noqa: E402

LAYER = "layer3.2.conv1"            # make_activity.py's operands
GEOMS = {"g1": (32, 8, 64), "g2": (16, 16, 32), "g3": (8, 32, 16)}   # make_activity.py --batch12/13
BUILD = {"fixed16": "versaaccel_amortise", "reshape": "versaaccel_amortise_reshape"}


def activity_operands():
    """Non-zero products of make_activity.py's operands, per (sparsity, geometry)
    (same image, same RNG draws)."""
    img = tg.resnet_inputs(1)[0]
    models = dict(tg.resnet_models())
    rng = np.random.default_rng(0)
    out = {}
    for tag in ("resnet50_dense", "resnet50_pruned90"):
        Af, Bf = capture_values(models[tag], {LAYER}, img, lambda m, x: m(x))[LAYER]
        r0, k0, p0 = (rng.integers(0, Af.shape[0] - 32), rng.integers(0, Af.shape[1] - 32),
                      rng.integers(0, Bf.shape[1] - 64))
        A = quantise(Af[r0:r0 + 32, k0:k0 + 32]); B = quantise(Bf[k0:k0 + 32, p0:p0 + 64])
        for g, (M, K, P) in GEOMS.items():
            out[(tag.replace("resnet50_", ""), g)] = float(
                ((A[:M, :K] != 0).sum(0) * (B[:K, :P] != 0).sum(1)).sum())
    return out


def calibrate():
    nz = activity_operands()
    d = pd.read_csv(os.path.join(tg.RESULTS, "genus_batch12_power.csv"))
    p = d.window.str.extract(r"(\w+?)_(g\d)_s(\d)_(on|off)")
    d["sp"], d["g"], d["shp"], d["skip"] = p[0], p[1], p[2], p[3]
    d = d[d.skip == "on"].copy()
    d["E"] = d.pJ_per_mac * d.macs                                   # pJ per window
    d["nz"] = [nz[(a, b)] for a, b in zip(d.sp, d.g)]
    rows, fit = [], []
    for build, gb in BUILD.items():
        x = d[d.build == gb]
        X, y = x[["cycles", "nz"]].values.astype(float), x.E.values
        (e_cyc, e_mac), *_ = np.linalg.lstsq(X, y, rcond=None)
        held = {}
        for g in GEOMS:                                              # C2: hold one geometry out
            tr = x[(x.g != g) & (x.shp == "0")]                    # calibrate on square only
            c, *_ = np.linalg.lstsq(tr[["cycles", "nz"]].values.astype(float), tr.E.values, rcond=None)
            for i, r in x[x.g == g].iterrows():
                held[i] = (c[0] * r.cycles + c[1] * r.nz) / r.E - 1
        for i, r in x.iterrows():
            fit.append(dict(build=build, window=r.window, cycles=r.cycles, nz=r.nz, measured_pJ=r.E,
                            fit_err=(e_cyc * r.cycles + e_mac * r.nz) / r.E - 1,
                            heldout_err=held[i]))
        mine = [f for f in fit if f["build"] == build]
        rows.append(dict(build=build, e_cyc_pJ=e_cyc, e_mac_pJ=e_mac, windows=len(x),
                         max_abs_fit_err=max(abs(f["fit_err"]) for f in mine),
                         max_abs_heldout_err=max(abs(f["heldout_err"]) for f in mine)))
    pd.DataFrame(fit).to_csv(os.path.join(tg.RESULTS, "energy_model_fit.csv"), index=False)
    return pd.DataFrame(rows)


def main():
    P = calibrate()
    P.to_csv(os.path.join(tg.RESULTS, "energy_model_params.csv"), index=False)
    print(P.to_string(index=False))
    f = os.path.join(tg.RESULTS, "tile_shape_policy_totals.csv")
    if not os.path.exists(f):
        print("no", f, "-- run tile_shape_policies.py first")
        return
    T = pd.read_csv(f)        # model, variant, policy, cycles, nzmac (held-out totals)
    fx = P.set_index("build").loc["fixed16"]; rs = P.set_index("build").loc["reshape"]
    rows = []
    for (m, v), x in T.groupby(["model", "variant"]):
        ref = x[x.policy == "fixed_16x16"].iloc[0]
        e_ref = fx.e_cyc_pJ * ref.cycles + fx.e_mac_pJ * ref.nzmac
        for _, r in x.iterrows():
            par = fx if r.policy == "fixed_16x16" else rs
            e = par.e_cyc_pJ * r.cycles + par.e_mac_pJ * r.nzmac
            rows.append(dict(model=m, variant=v, policy=r.policy, cycle_speedup=ref.cycles / r.cycles,
                             energy_ratio=e / e_ref, cycle_share_of_energy=par.e_cyc_pJ * r.cycles / e))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(tg.RESULTS, "energy_model_policies.csv"), index=False)
    piv = out[out.variant == "original"].pivot_table(index="model", columns="policy",
                                                     values="energy_ratio")
    print("\nWhole-model compute energy relative to the fixed 16x16 build (<1 = less energy)")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
