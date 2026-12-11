"""Bring ~/Downloads/VersaAccel_Results_Explained.xlsx up to Rev 22 (Genus batches 6-8).

Edits the existing workbook in place (sheets, styles and formulas kept), like
update_workbook_rev21.py. It changes:

  All Results         row "Reshaping pays in silicon..." restated (batch 8);
                      seven new rows: clock gating, and the six proposed
                      mechanisms N1-N6 with their measured outcome
  Summary             source line; verdict COUNTIF ranges widened to the new rows
  Top Highlights      rank 2 per-area number; new rank 17 (clock gating)
  Synthesis           batches 6-8 table appended below the existing tables
  Proposed Next Work  an "Outcome (Rev 22)" column

Usage: python experiments/update_workbook_rev22.py [path.xlsx]
"""
import copy, os, sys
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Downloads/VersaAccel_Results_Explained.xlsx")
BLUE = Font(color="1F4E79")
BOLD = Font(bold=True)
TITLE = Font(bold=True, size=13)
GREEN = PatternFill("solid", fgColor="E2EFDA")
YELLOW = PatternFill("solid", fgColor="FFF2CC")
WRAP = Alignment(wrap_text=True, vertical="top")


def find_row(ws, col, text):
    for r in range(1, ws.max_row + 1):
        v = ws.cell(row=r, column=col).value
        if isinstance(v, str) and text in v:
            return r
    raise KeyError(f"{ws.title}: no row with {text!r} in column {col}")


def copy_style(ws, src_row, dst_row):
    for c in range(1, ws.max_column + 1):
        s, d = ws.cell(row=src_row, column=c), ws.cell(row=dst_row, column=c)
        if s.has_style:
            d.font, d.fill = copy.copy(s.font), copy.copy(s.fill)
            d.border, d.alignment = copy.copy(s.border), copy.copy(s.alignment)
    ws.row_dimensions[dst_row].height = ws.row_dimensions[src_row].height


def put(ws, r, values, font=None, fill=None):
    for j, v in enumerate(values, start=1):
        if v is None:
            continue
        c = ws.cell(row=r, column=j, value=v)
        if font is not None:
            c.font = copy.copy(font)
        elif isinstance(v, (int, float)):
            c.font = copy.copy(BLUE)
        if fill is not None:
            c.fill = copy.copy(fill)


NEW_ROWS = [
    ("Synthesis", "Clock gating cuts VersaAccel's energy per MAC by a quarter to a half",
     "Default build: 4.22 -> 3.12 pJ/MAC dense (-26%), 2.56 -> 1.35 pruned90 (-47%), for +3.8% cell "
     "area (1,100 inferred clock-gate cells); meets 2.5 ns",
     "Same build, same VCDs, without clock gating (batch 6)", "★ Strong positive",
     "Letting the synthesis tool switch off the clock to registers that are not changing saves a "
     "quarter of the energy on dense data and almost half on pruned data, because the registers of "
     "skipped steps stop clocking.",
     "Skipping now saves energy, not just cycles: pruned operands cost 43% of dense ones per MAC.",
     "The systolic and SIGMA baselines were synthesised without it; batch 9 re-runs them with it "
     "before any cross-design energy ratio is quoted.", "§7.16 (Rev 22)"),
    ("Proposed mechanisms (Rev 22)", "N1: skip the load (k-slice-compressed operands)",
     "Load -15.6% (BERT pruned90), -9.8% (ResNet pruned90); end to end 1.14x / 1.08x on the "
     "1-element bus; dense BERT +1.8%; no measurable area (1.842 mm2, meets 2.5 ns)",
     "Uncompressed load, same RTL", "Positive",
     "Sending only the nonzero k-slices, each group of 16 preceded by a bitmap word, cuts the data "
     "moved into the accelerator on pruned layers.",
     "Free in silicon; a memory-traffic and energy result.",
     "Speed gain only while load-bound on a narrow bus (<= 1.02x at 16 elements/cycle).",
     "§7.16 N1"),
    ("Proposed mechanisms (Rev 22)", "N2: structure monitor -- measure, don't predict",
     "Shape choice = exact argmin in 32/32 GEMMs; 1.037x (BERT pruned90) / 1.055x (ResNet pruned90) "
     "over the best fixed shape; monitor area ~0 on top of square + tall (2.101 vs 2.117 mm2)",
     "Best single fixed tile shape; learned predictor (§5.2)", "★ Strong positive",
     "After loading, the hardware counts each tile's skippable steps from the bitmaps it already has "
     "and runs the cheaper tile shape -- exact, no training.",
     "Turns the negative predictor result into a design rule: the information is already in the "
     "bitmaps, and reading it costs nothing measurable.",
     "Needs the square + tall array (+12.9%).", "§7.16 N2"),
    ("Proposed mechanisms (Rev 22)", "N3: structure-aware cost-model term",
     "Beta-binomial f(T) fitted at T = 4 and 16 predicts skip saving at 8/32/64 within 0.1-0.2% "
     "(BERT), 1.9-7.1% (ResNet); i.i.d. extrapolation 0.23-1.35x off",
     "Density-based (i.i.d.) sparsity term", "Positive",
     "Two parameters per layer capture how zeros cluster, so the saving at any tile size follows "
     "from two measurements.", "A reusable modelling contribution with RTL-exact validation.",
     "ResNet at T = 64: 0.85x of measured.", "§7.16 N3"),
    ("Proposed mechanisms (Rev 22)", "N4: grouped skipping (two groups of 8 per tile edge)",
     "Skipping gain alone, fill once per GEMM, K = 32: 1.21x (BERT pruned90, columns), "
     "1.08-1.10x (ResNet); cost +27.9% (per-tile fill), +30.1% over AMORTISE; meets 2.5 ns",
     "Square-tile skipping, same RTL", "Caveat / limitation",
     "Letting each half of the tile skip on its own schedule finds more skippable steps, on the edge "
     "the zeros favour.", "Confirms the tile-height analysis in hardware, exactly.",
     "Loses per area (1.21x for 1.30x area): an analysis result, not a design recommendation.",
     "§7.16 N4"),
    ("Proposed mechanisms (Rev 22)", "N5: causal-attention skipping",
     "<= 1.2% of OPT-125m MACs at L <= 128; ~15% only at L = 2048",
     "All attention MACs", "Honest negative (adds credibility)",
     "The masked half of attention is already skipped by the existing logic, but attention is too "
     "small a share of the work at these lengths to matter.",
     "Shows the Transformer gap is not closed by a cheap trick.", "Long-context models differ.",
     "§7.16 N5"),
    ("Proposed mechanisms (Rev 22)", "N6: skip-or-gate (gate the zeros that cannot be skipped)",
     "With clock gating in both builds: +1.4% area, +2.6% (dense) / +5.2% (pruned90) energy per MAC. "
     "First version (no clock gating): +40.6% area, missed 2.5 ns by 78 ps",
     "Default build + clock gating", "Honest negative (adds credibility)",
     "Holding the accumulator on zero operands costs more in its zero-flag registers than it saves, "
     "once clock gating and step skipping have taken the easy savings.",
     "Measured, with the fair baseline; the energy win is clock gating itself.",
     "Element-level gating may still pay in designs without step skipping.", "§7.16 N6"),
]


def all_results(ws):
    r = find_row(ws, 3, "Reshaping pays in silicon")
    ws.cell(row=r, column=3).value = "Reshaping pays in silicon for weight-pruned Transformers"
    ws.cell(row=r, column=4).value = (
        "Batch 8: square + tall array +12.9% area, meets 2.5 ns (batch 5: +20.6%, -42 ps); per area "
        "at 2.5 ns 1.24x on pruned BERT, 0.99x (break-even) on pruned ResNet. Three-shape array: "
        "+43-57% and misses 2.8 ns -- a net loss everywhere")
    ws.cell(row=r, column=6).value = "Positive"
    ws.cell(row=r, column=7).value = (
        "Choosing tile orientation by where the zeros are is worth up to 1.40x, and the square + tall "
        "hardware now pays for itself on weight-pruned Transformers and breaks even on CNNs.")
    ws.cell(row=r, column=9).value = ("Quote the per-area numbers with the speedup; 2.4 ns for the tall "
                                     "build is batch 9.")
    ws.cell(row=r, column=10).value = "§7.15-§7.16, claim 22"
    last = max(rr for rr in range(5, ws.max_row + 1) if isinstance(ws.cell(row=rr, column=1).value, int))
    n = ws.cell(row=last, column=1).value
    if any(ws.cell(row=rr, column=3).value == NEW_ROWS[0][1] for rr in range(5, last + 1)):
        return last                                   # already applied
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
        "Source: PROJECT_REPORT.md Rev 22 (§7.16, Genus batches 6-8) and results/*.csv "
        "(cost model: published, floored at the MAC bound)")
    for rr in range(1, ws.max_row + 1):
        v = ws.cell(row=rr, column=2).value
        if isinstance(v, str) and v.startswith("=COUNTIF('All Results'!$F$5:$F$"):
            ws.cell(row=rr, column=2).value = (
                f"=COUNTIF('All Results'!$F$5:$F${max(last, 60)},A{rr})")
    r = find_row(ws, 1, "Pending synthesis")
    ws.cell(row=r, column=3).value = "Waiting on Genus batch 9 (clock-gated baselines, combined build)."


def highlights(ws):
    r = find_row(ws, 2, "Tile orientation follows the zeros")
    ws.cell(row=r, column=3).value = (
        "1.40x pruned BERT on the RTL's reshapeable array (wrong orientation 0.85x); square + tall "
        "+12.9% area at 2.5 ns -> 1.24x per area (batch 8); the structure monitor picks it exactly at "
        "no extra area")
    if any(ws.cell(row=rr, column=2).value and "Clock gating" in str(ws.cell(row=rr, column=2).value)
           for rr in range(1, ws.max_row + 1)):
        return
    last = max(rr for rr in range(4, ws.max_row + 1) if ws.cell(row=rr, column=1).value is not None)
    dst = last + 1
    copy_style(ws, last, dst)
    put(ws, dst, [str(int(ws.cell(row=last, column=1).value) + 1),
                  "Clock gating makes skipping save energy",
                  "-26% dense, -47% pruned90 energy per MAC for +3.8% area",
                  "The skipped steps' registers stop clocking, so the cycle saving becomes an energy "
                  "saving; measured from real-operand activity.",
                  "With clock gating, a 90%-pruned layer costs 1.35 pJ per MAC on VersaAccel, 43% of "
                  "a dense one, for 3.8% more area."])


SYN_ROWS = [
    ("default", "6", 1875000, "0", "4.22 / 2.56"),
    ("default + clock gating", "7", 1946000, "0", "3.12 / 1.35"),
    ("N6 gate + clock gating", "7", 1973000, "0", "3.20 / 1.42"),
    ("N1 cload", "8", 1842000, "0", "-"),
    ("AMORTISE", "8", 1932000, "0", "-"),
    ("square + tall", "8", 2117000, "0", "-"),
    ("square + tall, two-cycle prime", "8", 2101000, "0", "-"),
    ("N2 monitor (square + tall)", "7", 2101000, "0", "-"),
    ("N4 group", "7", 2398000, "0", "-"),
    ("N4 group + AMORTISE", "8", 2514000, "0", "-"),
]


def synthesis(ws):
    if any(ws.cell(row=rr, column=1).value and "batches 6-8" in str(ws.cell(row=rr, column=1).value)
           for rr in range(1, ws.max_row + 1)):
        return
    r0 = ws.max_row + 2
    put(ws, r0, ["Rev 22: Genus batches 6-8 -- slow corner, 2.5 ns, cell area"], TITLE)
    put(ws, r0 + 1, ["Build", "Batch", "Cell area (um2)", "vs default", "Slack (ps)",
                     "Energy dense / pruned90 (pJ/MAC)"], BOLD)
    for i, (name, b, area, slack, e) in enumerate(SYN_ROWS):
        rr = r0 + 2 + i
        put(ws, rr, [name, b, area, f"=C{rr}/$C${r0 + 2}-1", slack, e])
        ws.cell(row=rr, column=4).number_format = "0.0%"
    put(ws, r0 + 3 + len(SYN_ROWS), ["Every build meets 2.5 ns; critical paths end in the PE MAC. "
                                     "Source: PROJECT_REPORT.md §7.16."])


OUTCOMES = [
    "Built + synthesised: load -15.6% / -9.8% on pruned layers, no measurable area. Keep.",
    "Built + synthesised: exact shape choice (32/32), 1.04-1.06x over best fixed shape, ~0 area. Keep.",
    "Done (Python): within 0.1-7% from two sizes. Keep.",
    "Built + synthesised: 1.08-1.21x for +28-30% area -- loses per area. Analysis result only.",
    "Analysed: <= 1.2% at L <= 128. No hardware.",
    "Built + synthesised: +2.6% / +5.2% energy with clock gating. Dropped; clock gating is the win.",
]


def proposed(ws):
    hdr = find_row(ws, 1, "Rank")
    ws.cell(row=hdr, column=8).value = "Outcome (Rev 22)"
    ws.cell(row=hdr, column=8).font = copy.copy(ws.cell(row=hdr, column=7).font)
    ws.cell(row=hdr, column=8).fill = copy.copy(ws.cell(row=hdr, column=7).fill)
    ws.column_dimensions["H"].width = 48
    for i, text in enumerate(OUTCOMES):
        c = ws.cell(row=hdr + 1 + i, column=8, value=text)
        c.alignment = copy.copy(WRAP)
        c.fill = copy.copy(YELLOW if ("Dropped" in text or "loses" in text or "No hardware" in text)
                           else GREEN)


def main():
    wb = openpyxl.load_workbook(PATH)
    last = all_results(wb["All Results"])
    summary(wb["Summary"], last)
    highlights(wb["Top Highlights"])
    synthesis(wb["Synthesis"])
    proposed(wb["Proposed Next Work"])
    wb.save(PATH)
    print(f"updated {PATH}: All Results now ends at row {last}")


if __name__ == "__main__":
    main()
