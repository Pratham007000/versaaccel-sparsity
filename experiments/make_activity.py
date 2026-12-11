"""B1c: switching-activity (VCD) files for Genus power, from real operands.

Genus's default toggle rate makes report_power an order-of-magnitude estimate
(section 7.11). This simulates each design on operands sliced from the SAME
real layer -- ResNet-50 layer3.2.conv1, one Imagenette image, dense and 90%
pruned -- with every output checked as usual, and dumps a VCD of the DUT:

  versaaccel_top  tb_regroup, 32x8x64 GEMM, skipping on   (dense and pruned90)
  systolic_top    tb_systolic_golden, 16x16 weights, 64 compute steps
  sigma_top       tb_sigma_golden, one FULL-mode 16-unit x 32-K run

Caveat for the comparison: systolic_top holds one activation per row for the
whole run (its dataflow), so its activity is lower than a streaming GEMM's
on the same values; that is a property of the baseline, not of the stimulus.

Writes syn/genus/activity/*.vcd (git-ignored) and prints the DUT instance path
and time window Genus needs (syn/genus/power_vcd.tcl).

Usage: python experiments/make_activity.py [--gate | --batch9]     (~2 min; needs iverilog)
"""
import os, re, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                     # noqa: E402
from regroup_rtl import write_hex, quantise, capture_values, RTL  # noqa: E402

ROOT = os.path.dirname(RTL.rstrip("/").rsplit("/idea2_veriflex", 1)[0] + "/x")
OUT = os.path.join(tg.ROOT, "syn", "genus", "activity")
LAYER = "layer3.2.conv1"
# --gate: VersaAccel only, the default build and the VERSAACCEL_GATE build (idea 6)
# on the same operands, for the skip-or-gate power run.
GATE_ONLY = "--gate" in sys.argv
# --batch9: VersaAccel only, the AMORTISE build and the combined "best" build
# (AMORTISE + compressed load + square/tall + monitor, run with +CLOAD=1 +SHAPE=3),
# for the clock-gated power runs of Genus batch 9.
BATCH9 = "--batch9" in sys.argv
# --batch10: the combined build only (after the batch 10 timing fixes), twice per
# sparsity: auto shape (+SHAPE=3, the monitor walks every tile) and the shape the
# monitor picks, fixed (no walk) -- "<sparsity>_fixed" -- so Genus separates the
# monitor's own energy from the rest of the build.
BATCH10 = "--batch10" in sys.argv
# --batch12 (week 3, C2): energy-model calibration and validation. The same
# operands through the AMORTISE build (fixed 16x16) and the AMORTISE + RESHAPE
# build (16x16 / 8x32 / 32x8), each with skipping ON and OFF -- same data,
# different cycle counts -- on two geometries, plus the systolic array with and
# without zero-value gating. Writes activity/<short>.windows for syn_genus.tcl.
BATCH12 = "--batch12" in sys.argv
# --batch13 (week 5): the square + tall build (AMORTISE + RESHAPE_TALL) against the
# fixed AMORTISE build on the same operands, square and tall, skipping on and off,
# on three geometries; g3 (K = 32) is the one where skipping changes the cycle
# count (batch 12's g1/g2 are bound by draining the outputs). The zero-gated
# systolic array is re-synthesised from batch 12's VCDs (its RTL fix leaves every
# signal unchanged), so it is not re-simulated.
BATCH13 = "--batch13" in sys.argv
GEOMS = {"g1": (32, 8, 64), "g2": (16, 16, 32),     # all fill IBUF 256 / WBUF 512
         "g3": (8, 32, 16)}
BEST = ["-DVERSAACCEL_AMORTISE", "-DVERSAACCEL_CLOAD", "-DVERSAACCEL_RESHAPE_TALL",
        "-DVERSAACCEL_MONITOR"]
# (name, defines, plusargs, extra register arrays to dump)
AMORT_ARRAYS = [("g_tbuf1.u_tbuf1.q", [16, 16]), ("ktag_i", [16]), ("ktag_j", [16]),
                ("wfirst", [34]), ("wcap", [34]), ("wbank", [34])]
BEST_ARRAYS = AMORT_ARRAYS + [("f1_ai_q", [16]), ("f2_ai_q", [16]), ("f3_ai_q", [16]),
                              ("mon_est", [2]), ("cl_o", [2]), ("cl_w", [2]), ("cl_cw", [2]),
                              ("cl_base", [2])]
if BATCH10:
    # (name, defines, plusargs, arrays, file suffix); "{shape}" = the monitor's pick
    VARIANTS = [("versaaccel_best", BEST, ["+CLOAD=1", "+SHAPE=3"], BEST_ARRAYS, ""),
                ("versaaccel_best", BEST, ["+CLOAD=1", "+SHAPE={shape}"], BEST_ARRAYS, "_fixed")]
elif BATCH9:
    VARIANTS = [("versaaccel_amortise", ["-DVERSAACCEL_AMORTISE"], [], AMORT_ARRAYS),
                ("versaaccel_best", BEST, ["+CLOAD=1", "+SHAPE=3"], BEST_ARRAYS)]
else:
    VARIANTS = [("versaaccel", [], [], [])] + \
               ([("versaaccel_gate", ["-DVERSAACCEL_GATE"], [], [])] if GATE_ONLY else [])
NR = NC = 16


# Register arrays per design: VCD leaves unpacked arrays out unless each element
# is listed, and these are the flops Genus most needs activity for. Paths are
# relative to the DUT instance. (name, dims)
ARRAYS = {
    "versaaccel": [("u_ibuf.q", [256]), ("u_wbuf.q", [512]), ("u_a_nz.q", [16, 256]),
                   ("u_b_nz.q", [256, 32]), ("u_tbuf.q", [16, 16]), ("khist", [16]),
                   ("kvalid", [16]), ("obuf", [256]), ("cpe_features", [9]),
                   # operand feed pipeline and output register (Rev 20)
                   ("f1_a_q", [16]), ("f1_b_q", [16]), ("f2_a_q", [16]), ("f2_b_q", [16]),
                   ("a_fd_q", [16]), ("f3_b_q", [16]), ("dvec_q", [16]), ("mask_q", [256]),
                   # VERSAACCEL_GATE zero flags at the array edge (Rev 22)
                   ("z_a_q", [16]), ("z_b_q", [16])],
    "systolic":   [("weight_reg", [16, 16]), ("accum", [16, 16]), ("a_fwd", [16, 17]),
                   ("act_buf", [16])],
    "sigma":      [("weight_store", [16, 32]), ("act_store", [32]), ("acc", [16, 16]),
                   ("dist_q", [16]), ("prod_q", [16, 16])],
}


# square + tall: the B bitmap has twice the column tiles (GC = NC/2)
ARRAYS["versaaccel_tall"] = [(n, [256, 64] if n == "u_b_nz.q" else d)
                             for n, d in ARRAYS["versaaccel"]]


def array_include(design, extra=()):
    """SystemVerilog statements dumping every element of the design's arrays."""
    path = os.path.join(OUT, f"dump_{design}{'_x' if extra else ''}.svh")
    with open(path, "w") as f:
        for name, dims in ARRAYS[design] + list(extra):
            if len(dims) == 1:
                f.write(f"for (int i = 0; i < {dims[0]}; i++) $dumpvars(0, dut.{name}[i]);\n")
            else:   # iverilog rejects variable indices into a 2-D element: unroll
                for i in range(dims[0]):
                    f.write(" ".join(f"$dumpvars(0, dut.{name}[{i}][{j}]);"
                                     for j in range(dims[1])) + "\n")
    return path


def unflatten(vcd, design, extra=()):
    """iverilog names element [i][j] of a 2-D array by its flat index; restore
    [i][j] so the names match the RTL (and Genus's register names)."""
    two_d = {}
    for name, d in ARRAYS[design] + list(extra):
        if len(d) == 2:
            two_d.setdefault(name.split(".")[-1], []).append(
                (name.rsplit(".", 1)[0] if "." in name else "", d[1]))
    out, scope = [], []
    pat = re.compile(r"^(\$var \S+ \d+ \S+ )\\?([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\](.*)$")
    for line in open(vcd):
        if line.startswith("$scope"):
            scope.append(line.split()[2])
        elif line.startswith("$upscope"):
            scope.pop()
        else:
            m = pat.match(line)
            if m and m.group(2) in two_d:
                here = ".".join(scope[2:])            # path below tb.dut
                for sub, ncol in two_d[m.group(2)]:
                    if here == sub:
                        k = int(m.group(3))
                        line = f"{m.group(1)}\\{m.group(2)}[{k // ncol}][{k % ncol}]{m.group(4)}\n"
        out.append(line)
    open(vcd, "w").writelines(out)


def sv(*files):
    return [os.path.join(RTL, f) for f in files]


def build_run(name, srcs, defines=(), plusargs=(), want_out=False):
    exe = os.path.join(OUT, f"{name}.vvp")
    subprocess.run(["iverilog", "-g2012", "-DSYNTHESIS", "-I", os.path.join(RTL, "versaaccel_rtl"), "-o", exe,
                    f'-DCPE_WEIGHT_DIR="{RTL}/weights"', *defines,
                    os.path.join(RTL, "common", "versaaccel_pkg.sv"), *srcs],
                   check=True, capture_output=True)
    out = subprocess.run(["vvp", "-n", exe, *plusargs], capture_output=True, text=True,
                         check=True).stdout
    os.remove(exe)
    ok = "[FAIL]" not in out and ("[PASS]" in out or "RESULT" in out)
    if "RESULT" in out:
        ok = ok and [l for l in out.splitlines() if l.startswith("RESULT")][0].split()[-1] == "0"
    return (ok, out) if want_out else ok


def batch12(batch13=False):
    os.makedirs(OUT, exist_ok=True)
    img = tg.resnet_inputs(1)[0]
    models = dict(tg.resnet_models())
    full = sorted(os.path.join(RTL, "versaaccel_rtl", f)
                  for f in os.listdir(os.path.join(RTL, "versaaccel_rtl")) if f.endswith(".sv"))
    rng = np.random.default_rng(0)
    # (name, defines, shapes per geometry, array-dump key)
    if batch13:
        builds = [("versaaccel_amortise", ["-DVERSAACCEL_AMORTISE"],
                   {g: [0] for g in GEOMS}, "versaaccel"),
                  ("versaaccel_amortise_tall", ["-DVERSAACCEL_AMORTISE", "-DVERSAACCEL_RESHAPE_TALL"],
                   {g: [0, 2] for g in GEOMS}, "versaaccel_tall")]
    else:
        builds = [("versaaccel_amortise", ["-DVERSAACCEL_AMORTISE"], {"g1": [0], "g2": [0]}, "versaaccel"),
                  ("versaaccel_amortise_reshape", ["-DVERSAACCEL_AMORTISE", "-DVERSAACCEL_RESHAPE"],
                   {"g1": [0, 1, 2], "g2": [0, 1, 2]}, "versaaccel")]
    windows = {b[0]: [] for b in builds}
    if not batch13:
        windows.update({"systolic": [], "systolic_zgate": []})
    bad = 0
    for tag in ("resnet50_dense", "resnet50_pruned90"):
        Af, Bf = capture_values(models[tag], {LAYER}, img, lambda m, x: m(x))[LAYER]
        r0, k0, p0 = (rng.integers(0, Af.shape[0] - 32), rng.integers(0, Af.shape[1] - 32),
                      rng.integers(0, Bf.shape[1] - 64))      # the same draws as batches 9-11
        A = quantise(Af[r0:r0 + 32, k0:k0 + 32]); B = quantise(Bf[k0:k0 + 32, p0:p0 + 64])
        short = tag.replace("resnet50_", "")
        fa, fb = os.path.join(OUT, "a.hex"), os.path.join(OUT, "b.hex")
        for g, (M, K, P) in GEOMS.items():
            write_hex(fa, A[:M, :K]); write_hex(fb, B[:K, :P])
            for name, defs, shapes, akey in builds:
                for shp in shapes.get(g, []):
                    for skip in ("on", "off"):
                        w = f"{short}_{g}_s{shp}_{skip}"
                        v = os.path.join(OUT, f"{name}_{w}.vcd")
                        plus = [f"+A={fa}", f"+B={fb}", f"+VCD={v}", f"+SHAPE={shp}"] + \
                               (["+VCDOFF=1"] if skip == "off" else [])
                        ok, out = build_run("v", full + sv("testbenches/tb_regroup.sv"),
                                            [f"-DRG_M={M}", f"-DRG_K={K}", f"-DRG_P={P}", *defs,
                                             f'-DDUMP_ARRAYS="{array_include(akey, AMORT_ARRAYS)}"'],
                                            plus, want_out=True)
                        unflatten(v, akey, AMORT_ARRAYS)
                        res = [l for l in out.splitlines() if l.startswith("RESULT")]
                        bad += not ok
                        windows[name].append(w)
                        print(f"  {name:28s} {w:22s} {'ok' if ok else 'FAIL'}  {res[0] if res else ''}"
                              f"  {os.path.getsize(v)/1e6:6.1f} MB", flush=True)
        if batch13:
            continue
        h = os.path.join(OUT, "sys.hex")
        write_hex(h, np.concatenate([B[:16, :16].T.ravel(), A[0, :16]]))
        for name, defs in (("systolic", []), ("systolic_zgate", ["-DSYSTOLIC_ZGATE"])):
            s_ = os.path.join(OUT, f"{name}_{short}.vcd")
            ok = build_run("s", sv("systolic_baseline/systolic_top.sv", "testbenches/tb_systolic_golden.sv"),
                           [*defs, f'-DPOWER_HEX="{h}"', f'-DDUMP_VCD="{s_}"', "-DPOWER_STEPS=64",
                            f'-DDUMP_ARRAYS="{array_include("systolic")}"'])
            unflatten(s_, "systolic")
            bad += not ok
            windows[name].append(short)
            print(f"  {name:28s} {short:22s} {'ok' if ok else 'FAIL'}  {os.path.getsize(s_)/1e6:6.1f} MB")
    for name, ws in windows.items():
        with open(os.path.join(OUT, f"{name}.windows"), "w") as f:
            f.write("\n".join(ws) + "\n")
    for f in ("a.hex", "b.hex", "sys.hex", "dump_versaaccel_x.svh", "dump_versaaccel_tall_x.svh",
              "dump_systolic.svh"):
        if os.path.exists(os.path.join(OUT, f)):
            os.remove(os.path.join(OUT, f))
    print(f"\n  {'ALL RUNS PASS' if not bad else f'{bad} RUNS FAILED'}; VCDs and *.windows in {OUT}")


def main():
    if BATCH12 or BATCH13:
        return batch12(batch13=BATCH13)
    os.makedirs(OUT, exist_ok=True)
    img = tg.resnet_inputs(1)[0]
    models = dict(tg.resnet_models())
    full = sorted(os.path.join(RTL, "versaaccel_rtl", f)
                  for f in os.listdir(os.path.join(RTL, "versaaccel_rtl")) if f.endswith(".sv"))
    rng = np.random.default_rng(0)
    print(f"  operands: ResNet-50 {LAYER}, one Imagenette image")
    for tag in ("resnet50_dense", "resnet50_pruned90"):
        Af, Bf = capture_values(models[tag], {LAYER}, img, lambda m, x: m(x))[LAYER]
        r0, k0, p0 = (rng.integers(0, Af.shape[0] - 32), rng.integers(0, Af.shape[1] - 32),
                      rng.integers(0, Bf.shape[1] - 64))
        A = quantise(Af[r0:r0 + 32, k0:k0 + 32]); B = quantise(Bf[k0:k0 + 32, p0:p0 + 64])
        short = tag.replace("resnet50_", "")
        # --- VersaAccel: 32x8x64 GEMM (fills IBUF 256 / WBUF 512), skipping on
        fa, fb = os.path.join(OUT, "a.hex"), os.path.join(OUT, "b.hex")
        write_hex(fa, A[:, :8]); write_hex(fb, B[:8, :])
        picked = None
        for vname, vdefs, vplus, vextra, *rest in VARIANTS:
            sfx = rest[0] if rest else ""
            if "{shape}" in " ".join(vplus):
                assert picked is not None, "the auto-shape run must come first"
                vplus = [a.replace("{shape}", str(picked)) for a in vplus]
            v = os.path.join(OUT, f"{vname}_{short}{sfx}.vcd")
            ok, out = build_run("v", full + sv("testbenches/tb_regroup.sv"),
                                ["-DRG_M=32", "-DRG_K=8", "-DRG_P=64", *vdefs,
                                 f'-DDUMP_ARRAYS="{array_include("versaaccel", vextra)}"'],
                                [f"+A={fa}", f"+B={fb}", f"+VCD={v}", *vplus], want_out=True)
            m = ([None] + list(re.finditer(r"^MONITOR\s+\d+\s+(\d)", out, re.M)))[-1]  # last run
            if "+SHAPE=3" in vplus:
                picked = int(m.group(1)) if m else None
            unflatten(v, "versaaccel", vextra)
            print(f"  {vname + sfx:22s} {short:9s} {'ok' if ok else 'FAIL'}  {os.path.getsize(v)/1e6:6.1f} MB"
                  f"  A zeros {np.mean(A[:, :8] == 0):.0%}, B zeros {np.mean(B[:8] == 0):.0%}"
                  f"  {' '.join(vplus)}{'  -> shape ' + m.group(1) if m else ''}")
        if GATE_ONLY or BATCH9 or BATCH10:
            continue
        # --- systolic: 16x16 real weights, 16 real activations, 64 steps
        h = os.path.join(OUT, "sys.hex")
        write_hex(h, np.concatenate([B[:16, :16].T.ravel(), A[0, :16]]))
        s = os.path.join(OUT, f"systolic_{short}.vcd")
        ok = build_run("s", sv("systolic_baseline/systolic_top.sv", "testbenches/tb_systolic_golden.sv"),
                       [f'-DPOWER_HEX="{h}"', f'-DDUMP_VCD="{s}"', "-DPOWER_STEPS=64",
                        f'-DDUMP_ARRAYS="{array_include("systolic")}"'])
        unflatten(s, "systolic")
        print(f"  systolic_top   {short:9s} {'ok' if ok else 'FAIL'}  {os.path.getsize(s)/1e6:6.1f} MB")
        # --- SIGMA: 16 units x K=32 real weights, one real activation vector
        h2 = os.path.join(OUT, "sig.hex")
        write_hex(h2, np.concatenate([B[:32, :16].T.ravel(), A[0, :32]]))
        g = os.path.join(OUT, f"sigma_{short}.vcd")
        ok = build_run("g", sv("versaaccel_rtl/benes_switch.sv", "versaaccel_rtl/distribution_network.sv",
                               "versaaccel_rtl/reduction_network.sv", "sigma_baseline/sigma_top.sv",
                               "testbenches/tb_sigma_golden.sv"),
                       [f'-DPOWER_HEX="{h2}"', f'-DDUMP_VCD="{g}"',
                        f'-DDUMP_ARRAYS="{array_include("sigma")}"'])
        unflatten(g, "sigma")
        print(f"  sigma_top      {short:9s} {'ok' if ok else 'FAIL'}  {os.path.getsize(g)/1e6:6.1f} MB")
    for f in ("a.hex", "b.hex", "sys.hex", "sig.hex",
              "dump_versaaccel.svh", "dump_versaaccel_x.svh", "dump_systolic.svh", "dump_sigma.svh"):
        if os.path.exists(os.path.join(OUT, f)):
            os.remove(os.path.join(OUT, f))
    print(f"\n  VCDs in {OUT}\n  DUT instances: tb_regroup/dut, tb_systolic_golden/dut, tb_sigma_golden/dut")


if __name__ == "__main__":
    main()
