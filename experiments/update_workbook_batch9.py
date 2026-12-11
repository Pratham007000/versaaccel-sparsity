"""Bring ~/Downloads/VersaAccel_Results_Explained.xlsx up to Genus batch 9.

Run after update_workbook_rev22.py. Edits the workbook in place (sheets, styles
and formulas kept). It changes:

  All Results     energy-per-MAC row restated with every design clock gated;
                  area row notes the clock-gated areas; reshaping row notes
                  that square + tall meets 2.4 ns; two new rows: AMORTISE
                  reaches the systolic array's pruned energy, and the combined
                  build (pending batch 10)
  Summary         source line, "Pending synthesis" meaning, COUNTIF ranges,
                  story line 7
  Top Highlights  rank 17 gains the cross-design ratio
  Synthesis       batch 9 table (energy ratios to the systolic array are formulas)

Usage: python experiments/update_workbook_batch9.py [path.xlsx]
"""
import copy, os, sys
import openpyxl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from update_workbook_rev22 import (find_row, copy_style, put, BOLD, TITLE,  # noqa: E402
                                   WRAP)

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Downloads/VersaAccel_Results_Explained.xlsx")

NEW_ROWS = [
    ("Synthesis", "With the fill paid once per GEMM, VersaAccel reaches the systolic array's "
     "energy on pruned layers",
     "AMORTISE + clock gating: 0.82 pJ/MAC at 90% pruned vs systolic 0.88 (0.93x); dense 3.41 vs "
     "1.44 (2.37x); 2.050 mm2, meets 2.5 ns; pruning saves 76% of its energy (systolic 39%)",
     "Systolic array, clock gated, same real operands (batch 9)", "Positive",
     "Skipping and clock gating compound: the skipped steps clock nothing, and paying the fill "
     "once packs the remaining work into fewer cycles, so on pruned data the flexible array is no "
     "longer the more expensive one.",
     "First result where VersaAccel pays no energy penalty on sparse work.",
     "Say 'reaches parity', not '7% better': a small 32x8x64 GEMM, and the activity files cover 98% "
     "of VersaAccel's flops but only 58% of the systolic array's.", "§7.16 batch 9"),
    ("Synthesis", "Combined build: AMORTISE + compressed load + square/tall + structure monitor",
     "Batch 9: 2.698 mm2, misses 2.5 ns by 185 ps; 4.84 / 1.07 pJ/MAC (dense / pruned90), "
     "provisional. Both failing paths fixed in the RTL (batch 10, no cycle cost on this GEMM)",
     "The single-mechanism builds", "Pending synthesis",
     "Putting every kept mechanism into one build is the project's headline design; batch 9 found "
     "two timing paths, now fixed and waiting on the Genus re-run.",
     "Shows the mechanisms combine correctly: full suite and 144 random runs pass.",
     "Energy includes the monitor's walk (19 of ~150 cycles); batch 10 also measures the build "
     "with the shape fixed to separate it.", "§7.16 batch 9-10"),
]

SYN9 = [  # design, cell area (um2), slack, dense, pruned90, flops annotated
    ("systolic", 917000, "0", 1.44, 0.88, "58%"),
    ("VersaAccel default (batch 7)", 1946000, "0", 3.12, 1.35, "74%"),
    ("VersaAccel AMORTISE", 2050000, "0", 3.41, 0.82, "98%"),
    ("SIGMA", 1527000, "-36", 9.77, 4.75, "94%"),
    ("VersaAccel combined (provisional)", 2698000, "-185", 4.84, 1.07, "81%"),
]


def all_results(ws):
    r = find_row(ws, 3, "Energy per MAC, compute phase")
    ws.cell(row=r, column=4).value = (
        "Every design clock gated (batch 9): VersaAccel 3.12 / 1.35 pJ/MAC dense / 90% pruned, "
        "systolic 1.44 / 0.88 (2.17x / 1.53x), SIGMA 9.77 / 4.75. Without clock gating (run 4): "
        "4.20 / 2.54 vs 1.89 / 1.32 (2.23x / 1.94x)")
    ws.cell(row=r, column=7).value = (
        "On the same flow VersaAccel costs about 2x the systolic array per MAC dense and 1.5x "
        "pruned; skipping saves it 57% of its energy on pruned data against 39% for the systolic "
        "array.")
    ws.cell(row=r, column=9).value = (
        "Quote the clock-gated ratios. Small GEMM; flops annotated 58% (systolic) to 98%, and "
        "unannotated flops get a default toggle rate.")
    ws.cell(row=r, column=10).value = "§7.15, §7.16 batch 9"

    r = find_row(ws, 3, "VersaAccel total area")
    v = ws.cell(row=r, column=4).value
    if "clock gated" not in v:
        ws.cell(row=r, column=4).value = v + "; clock gated (batch 9): 1.946 vs 0.917 mm² (2.12×)"

    r = find_row(ws, 3, "Reshaping pays in silicon")
    ws.cell(row=r, column=9).value = (
        "Quote the per-area numbers with the speedup. Batch 9: the square + tall build also meets "
        "2.4 ns (2.203 mm²), so reshaping costs no clock speed.")

    last = max(rr for rr in range(5, ws.max_row + 1) if isinstance(ws.cell(row=rr, column=1).value, int))
    if any(ws.cell(row=rr, column=3).value == NEW_ROWS[0][1] for rr in range(5, last + 1)):
        return last                                   # already applied
    n = ws.cell(row=last, column=1).value
    for i, row in enumerate(NEW_ROWS, start=1):
        dst = last + i
        copy_style(ws, last, dst)
        put(ws, dst, [n + i, *row])
        for c in range(1, 11):
            ws.cell(row=dst, column=c).alignment = copy.copy(WRAP)
    return last + len(NEW_ROWS)


def summary(ws, last):
    r = find_row(ws, 1, "Source:")
    ws.cell(row=r, column=1).value = (
        "Source: PROJECT_REPORT.md Rev 22 (§7.16, Genus batches 6-9) and results/*.csv "
        "(cost model: published, floored at the MAC bound)")
    for rr in range(1, ws.max_row + 1):
        v = ws.cell(row=rr, column=2).value
        if isinstance(v, str) and v.startswith("=COUNTIF('All Results'!$F$5:$F$"):
            ws.cell(row=rr, column=2).value = (
                f"=COUNTIF('All Results'!$F$5:$F${max(last, 64)},A{rr})")
    r = find_row(ws, 1, "Pending synthesis")
    ws.cell(row=r, column=3).value = "Waiting on Genus batch 10 (the combined build, timing fixed)."
    r = find_row(ws, 1, "7. Flexibility is cheap")
    ws.cell(row=r, column=1).value = (
        "7. Flexibility is cheap where it lives: PE array + Benes + reduction is 1.20× the systolic "
        "array, the networks 0.6%; VersaAccel runs at ~430 MHz (systolic ~475) and switching "
        "configuration costs ≤ 9 cycles. With every design clock gated it costs 2.17× the systolic "
        "array's energy per MAC dense and 1.53× pruned, and with the fill amortised it reaches the "
        "systolic array on pruned layers. Reshaping (+12.9%, square + tall, meets 2.4 ns) pays on "
        "weight-pruned Transformers.")


def highlights(ws):
    r = find_row(ws, 2, "Clock gating makes skipping save energy")
    ws.cell(row=r, column=3).value = (
        "-26% dense, -47% pruned90 energy per MAC for +3.8% area; with every design clock gated, "
        "2.17x / 1.53x the systolic array (AMORTISE: 0.82 vs 0.88 pJ/MAC pruned)")
    ws.cell(row=r, column=5).value = (
        "With clock gating, a 90%-pruned layer costs 1.35 pJ per MAC on VersaAccel, 43% of a dense "
        "one, for 3.8% more area; with the tile fill paid once per GEMM it costs 0.82 pJ, on par "
        "with a clock-gated systolic array (0.88 pJ).")


def synthesis(ws):
    if any(ws.cell(row=rr, column=1).value and "batch 9" in str(ws.cell(row=rr, column=1).value)
           for rr in range(1, ws.max_row + 1)):
        return
    r0 = ws.max_row + 2
    put(ws, r0, ["Rev 22: Genus batch 9 -- every design clock gated, slow corner, 2.5 ns, "
                 "compute-window power on the same real operands"], TITLE)
    put(ws, r0 + 1, ["Design", "Cell area (um2)", "Slack (ps)", "Dense (pJ/MAC)",
                     "90% pruned (pJ/MAC)", "Dense / systolic", "Pruned / systolic",
                     "Pruning saves", "Flops annotated"], BOLD)
    s = r0 + 2                                       # systolic row
    for i, (name, area, slack, d, p, ann) in enumerate(SYN9):
        rr = r0 + 2 + i
        put(ws, rr, [name, area, slack, d, p, f"=D{rr}/$D${s}", f"=E{rr}/$E${s}",
                     f"=1-E{rr}/D{rr}", ann])
        for c, fmt in ((6, "0.00x"), (7, "0.00x"), (8, "0%")):
            ws.cell(row=rr, column=c).number_format = fmt.replace("x", '"×"')
    rr = r0 + 3 + len(SYN9)
    put(ws, rr, ["Square + tall at 2.4 ns (no clock gating): 2,203,000 um2, slack 0 -- reshaping "
                 "costs no clock speed."])
    put(ws, rr + 1, ["Combined build: AMORTISE + compressed load + square/tall + monitor; its two "
                     "failing paths are fixed in the RTL, re-run in batch 10. Source: "
                     "PROJECT_REPORT.md §7.16."])


def main():
    wb = openpyxl.load_workbook(PATH)
    last = all_results(wb["All Results"])
    summary(wb["Summary"], last)
    highlights(wb["Top Highlights"])
    synthesis(wb["Synthesis"])
    wb.save(PATH)
    print(f"updated {PATH}: All Results now ends at row {last}")


if __name__ == "__main__":
    main()
