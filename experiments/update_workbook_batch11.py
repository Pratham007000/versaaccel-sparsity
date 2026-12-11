"""Bring ~/Downloads/VersaAccel_Results_Explained.xlsx up to Genus batch 11.

Run after update_workbook_batch9.py. Edits in place:
  All Results  row #60 (combined build) gets its final numbers; verdict Positive
  Summary      source line, "Pending synthesis" meaning (none outstanding)
  Synthesis    batch 11 row for the combined build under the batch 9 table

Usage: python experiments/update_workbook_batch11.py [path.xlsx]
"""
import os, sys
import openpyxl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from update_workbook_rev22 import find_row, copy_style, put  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Downloads/VersaAccel_Results_Explained.xlsx")
NAME = "Combined build: AMORTISE + compressed load + square/tall + structure monitor"


def all_results(ws):
    r = find_row(ws, 3, NAME)
    ws.cell(row=r, column=4).value = (
        "Batch 11: 2.591 mm2 (1.26x AMORTISE), misses 2.5 ns by 5 ps (~2.505 ns, 421 paths, all in "
        "the PE MAC); 4.68 / 1.02 pJ/MAC dense / pruned90 (3.25x / 1.16x systolic); shape fixed "
        "4.82 / 0.96")
    ws.cell(row=r, column=6).value = "Positive"
    ws.cell(row=r, column=7).value = (
        "Every kept mechanism fits in one build at essentially full clock: the two batch-9 timing "
        "paths are gone (-185 -> -5 ps) once the tile-end logic is simplified and the 16 cut-select "
        "copies are kept. It spends more energy per MAC than AMORTISE alone on this small GEMM; "
        "its gains are cycles and load traffic.")
    ws.cell(row=r, column=8).value = (
        "Shows the mechanisms combine correctly (full suite and 144 random runs pass) with no "
        "real clock cost.")
    ws.cell(row=r, column=9).value = (
        "Say 'closes at ~2.505 ns (0.2% short of 2.5 ns)', not 'meets 2.5 ns'. Quote AMORTISE, "
        "not this build, for energy; the monitor's own cost is <= ~6% (within the estimate's "
        "noise).")
    ws.cell(row=r, column=10).value = "§7.16 batches 9-11"


def summary(ws):
    r = find_row(ws, 1, "Source:")
    ws.cell(row=r, column=1).value = (
        "Source: PROJECT_REPORT.md Rev 22 (§7.16, Genus batches 6-11) and results/*.csv "
        "(cost model: published, floored at the MAC bound)")
    r = find_row(ws, 1, "Pending synthesis")
    ws.cell(row=r, column=3).value = "None outstanding: batch 11 closed the combined build."


def synthesis(ws):
    if any(ws.cell(row=rr, column=1).value == "VersaAccel combined (batch 11)"
           for rr in range(1, ws.max_row + 1)):
        return
    r60 = find_row(ws, 1, "VersaAccel combined (provisional)")
    ws.cell(row=r60, column=1).value = "VersaAccel combined (batch 9)"
    t = find_row(ws, 1, "Genus batch 9")
    s = next(r for r in range(t, r60) if ws.cell(row=r, column=1).value == "systolic")
    rr = r60 + 1
    copy_style(ws, r60, rr)
    put(ws, rr, ["VersaAccel combined (batch 11)", 2591000, "-5", 4.68, 1.02,
                 f"=D{rr}/$D${s}", f"=E{rr}/$E${s}", f"=1-E{rr}/D{rr}", "80%"])
    for c, fmt in ((6, '0.00"×"'), (7, '0.00"×"'), (8, "0%")):
        ws.cell(row=rr, column=c).number_format = fmt
    n = find_row(ws, 1, "Combined build: AMORTISE + compressed load")
    ws.cell(row=n, column=1).value = (
        "Combined build: AMORTISE + compressed load + square/tall + monitor. Batch 10 fixed the "
        "tile-end path (-104 ps); batch 11 kept the 16 cut-select copies (-5 ps, MAC-limited). "
        "Shape fixed (no monitor walk): 4.82 / 0.96 pJ/MAC. Source: PROJECT_REPORT.md §7.16.")


def main():
    wb = openpyxl.load_workbook(PATH)
    all_results(wb["All Results"])
    summary(wb["Summary"])
    synthesis(wb["Synthesis"])
    wb.save(PATH)
    print(f"updated {PATH}")


if __name__ == "__main__":
    main()
