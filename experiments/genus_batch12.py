"""Batch 12 (OUTPUT_r29): parse the Genus reports into the two CSVs the analysis uses.

Genus output is not kept in the repository (netlists and databases are not
redistributable, and the reports are large), so this parser runs once on the
returned folder and its CSVs are committed.

  results/genus_batch12_builds.csv  build, clock, cell / net / total area (um^2), worst slack (ps),
                                    violating paths, per-block cell area (PE array, nz bitmaps,
                                    top-level logic outside the named blocks)
  results/genus_batch12_power.csv   build, window, cycles, MACs, average power (mW),
                                    pJ/MAC = power x window / MACs, flop annotation %

Window lengths and MAC counts come from syn/genus/activity/power_windows.csv.
Usage: python experiments/genus_batch12.py /path/to/OUTPUT_r29            (batch 12)
       python experiments/genus_batch12.py /path/to/OUTPUT_r30 batch13    (batch 13:
       writes results/genus_batch13_*.csv; batch14 likewise, two clocks per build)
"""
import csv, glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
WIN = os.path.join(ROOT, "syn", "genus", "activity", "power_windows.csv")
BUILDS = {"versaaccel_top_amortise_reshape": "versaaccel_amortise_reshape",
          "versaaccel_top_amortise_tall": "versaaccel_amortise_tall",
          "versaaccel_top_amortise": "versaaccel_amortise",
          "versaaccel_top_best": "versaaccel_best",
          "systolic_top_zgate": "systolic_zgate",
          "systolic_top_default": "systolic"}


def area(d, design):
    rows, top = {}, None
    seen = False
    for line in open(os.path.join(d, "area_hier.rpt" if os.path.exists(os.path.join(d, "area_hier.rpt"))
                                  else "area.rpt")):
        if line.startswith("-----"):
            seen = True
            continue
        if not seen:
            continue
        s = line.split()
        if line.startswith(design) and len(s) >= 5:
            top = tuple(map(float, s[2:5]))                 # cell, net, total
        elif line.startswith("  ") and not line.startswith("    ") and len(s) >= 6:
            rows[s[0]] = float(s[3])                         # child cell area
    return top, rows


def timing(d):
    q = open(os.path.join(d, "qor.rpt")).read()
    m = re.search(r"^clk\s+(\S+)\s+(\S+)\s+(\d+)", q, re.M)
    return float(m.group(1)), int(m.group(3))


def main(out, tag="batch12"):
    win = {(r["design"], r["sparsity"]): r for r in csv.DictReader(open(WIN))}
    brows, prows = [], []
    for d in sorted(glob.glob(os.path.join(out, "*_cg"))):
        b = os.path.basename(d)
        key = re.sub(r"_slow.*", "", b)
        if key not in BUILDS:
            continue
        name, design = BUILDS[key], key.split("_top")[0] + "_top"
        clk = re.search(r"_([\d.]+)ns_", b).group(1)
        (cell, net, tot), kids = area(d, design)
        slack, viol = timing(d)
        brows.append(dict(build=name, clock_ns=clk, cell_um2=cell, net_um2=net, total_um2=tot,
                          slack_ps=slack, violating_paths=viol,
                          pe_array_um2=kids.get("pe_arr", 0.0),
                          nz_bitmaps_um2=kids.get("u_a_nz", 0.0) + kids.get("u_b_nz", 0.0),
                          top_logic_um2=cell - sum(kids.values()) if kids else 0.0))
        for f in sorted(glob.glob(os.path.join(d, "power_*_compute.rpt"))):
            if "power_hier" in f:
                continue
            w = re.match(r"power_(.*)_compute\.rpt", os.path.basename(f)).group(1)
            txt = open(f).read()
            tot_w = float(re.search(r"Subtotal\s+\S+\s+\S+\s+\S+\s+(\S+)", txt).group(1))
            a = f.replace(os.sep + "power_", os.sep + "annotation_")
            fl = re.search(r"Flop\s+\d+\s+\d+\s+\d+\s+\d+\s+(\S+)%", open(a).read()) if os.path.exists(a) else None
            r = win[(name, w)]
            prows.append(dict(build=name, clock_ns=clk, window=w, cycles=int(r["cycles"]), macs=int(r["macs"]),
                              power_mW=round(tot_w * 1e3, 4),
                              pJ_per_mac=round(tot_w * float(r["window_ns"]) * 1e-9 / int(r["macs"]) * 1e12, 4),
                              flop_annotated_pct=float(fl.group(1)) if fl else None))
    for fn, rows in ((f"genus_{tag}_builds.csv", brows), (f"genus_{tag}_power.csv", prows)):
        if not rows:                       # area-only batch (e.g. batch 16): no power CSV
            continue
        with open(os.path.join(RES, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in brows:
        print(f"  {r['build']:28s} {r['clock_ns']:>4s} ns  cell {r['cell_um2']/1e6:.3f} mm2  "
              f"slack {r['slack_ps']:+.1f} ps ({r['violating_paths']} paths)")
    print(f"  {len(prows)} power windows -> results/genus_{tag}_power.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
