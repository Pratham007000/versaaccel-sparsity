"""Bring ~/Downloads/VersaAccel_Results_Explained.xlsx up to Rev 21.

The script that built the workbook (Rev 17-19) lived in a scratch folder and was
lost, so this edits the existing workbook in place, keeping its sheets, styles
and formulas, and lives in the repo. It changes:

  Synthesis          rewritten: Genus runs 3-4 (slow corner) -- Fmax, area,
                     VersaAccel block breakdown, option costs, energy per MAC
  Switch-Cost Sweep  the RTL-measured switch cost (B2) added below the sweep
  Fill & Streaming   real-slice cycles re-measured on the Rev 20 RTL
  All Results        rows superseded by runs 3-4 and B2 rewritten; new rows
  Summary            Rev 21 source line, story line 7, verdict ranges

Usage: python experiments/update_workbook_rev21.py [path.xlsx]
"""
import copy, os, sys
import openpyxl
from openpyxl.styles import Font, PatternFill

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Downloads/VersaAccel_Results_Explained.xlsx")
BLUE = Font(color="1F4E79")
BOLD = Font(bold=True)
TITLE = Font(bold=True, size=13)
GREEN = PatternFill("solid", fgColor="E2EFDA")
YELLOW = PatternFill("solid", fgColor="FFF2CC")


def clear(ws):
    for row in ws.iter_rows():
        for c in row:
            c.value = None
            c.fill = PatternFill()
            c.font = Font()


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


def synthesis(ws):
    clear(ws)
    put(ws, 1, ["Genus runs 3-4 -- Cadence Genus 21.10, gsclib045 SLOW corner (0.9 V, 125 C), "
                "identical constraints, Rev 20 RTL (pipelined operand feed)"], TITLE)
    put(ws, 2, ["Source: PROJECT_REPORT.md section 7.15; OUTPUT_r20 (run 3) and OUTPUT_r21 (run 4). "
                "Run 1 (fast corner, Benes/CPE folded away) is superseded."])
    put(ws, 4, ["Metric", "Systolic", "SIGMA", "VersaAccel", "Note"], BOLD)
    rows = [
        ("Multipliers", 256, 256, 256, "All three at equal compute."),
        ("Last met clock (ns)", 2.5, 2.6, 2.4, "Systolic misses 2.1 ns by 3 ps; Fmax = 1/critical path."),
        ("Critical path when pushed (ns)", 2.103, 2.523, 2.329, "Systolic MAC; SIGMA product->FAN; VersaAccel skip-schedule generator."),
        ("Fmax (MHz)", "=1000/B7", "=1000/C7", "=1000/D7", "VersaAccel 10% below systolic, 8% above SIGMA."),
        ("Cell area at 2.5 ns (um2)", 944730, 1551021, 1867000, "SIGMA misses 2.5 ns by 23 ps (1,317,000 um2 at 2.6 ns, met)."),
        ("Area vs systolic", "=B9/$B$9", "=C9/$B$9", "=D9/$B$9", "VersaAccel 1.98x the systolic array, 1.20x SIGMA."),
        ("Sequential cells", 16423, 25439, 51908, "SIGMA 25.4k = the fair 256-multiplier design (B1f)."),
        ("Energy, dense (pJ/MAC)", 1.89, 12.78, 4.20, "Compute phase only (power_windows.py); same real operands."),
        ("Energy, 90% pruned (pJ/MAC)", 1.32, 4.96, 2.54, "SIGMA's test is 512 MACs in 22 cycles: pessimistic."),
        ("Energy saved by pruning", "=1-B13/B12", "=1-C13/C12", "=1-D13/D12", "VersaAccel also saves cycles (288 -> 283)."),
        ("Flops annotated by the VCD", 0.66, 0.996, 0.75, "Unannotated flops take default activity: ratios +-~20%."),
        ("Power, vectorless at 2.5 ns (mW)", 153.7, 441.2, 255.6, "Default toggle rate -- scale only."),
    ]
    for i, r in enumerate(rows):
        put(ws, 5 + i, list(r))
    put(ws, 18, ["VersaAccel area by block (run 3, 2.5 ns)"], BOLD)
    put(ws, 19, ["Block", "Cell area (um2)", "Share", None, "What it is"], BOLD)
    blocks = [
        ("PE array", 1118093, "256 PEs, 4,367 um2 each"),
        ("Controller, operand feed, schedule (top)", 405313, "Flattened into versaaccel_top"),
        ("Nonzero bitmaps (a_nz + b_nz)", 111866, "Zero-skip k-slice bitmaps"),
        ("Operand buffers (ibuf + wbuf)", 107759, "Flip-flop storage (SRAM in a real chip)"),
        ("Output tile buffer (tbuf)", 63702, "Double buffer that makes the drain free"),
        ("CPE", 45133, "Trained INT8 MLP, 6 stages"),
        ("Reduction network", 7861, ""),
        ("Benes distribution network", 4290, ""),
    ]
    for i, (n, a, w) in enumerate(blocks):
        put(ws, 20 + i, [n, a, f"=B{20 + i}/SUM($B$20:$B$27)", None, w])
    put(ws, 28, ["PE array + both networks vs whole systolic array", "=(B20+B26+B27)/B9", None, None,
                 "1.20x: the reconfigurable datapath itself is cheap."], fill=GREEN)
    put(ws, 30, ["Cost of each RTL option (area over default, 2.5 ns)"], BOLD)
    put(ws, 31, ["Option", "Cell area (um2)", "vs default", "Timing at 2.5 ns", "Buys"], BOLD)
    opts = [
        ("Default", 1864162, "met", ""),
        ("Fill amortisation (B10)", 1948074, "met", "Skip saving ~2x (section 7.13)"),
        ("+ streamed activations (B12)", 1911979, "met", "Load hidden, 1.33x end to end"),
        ("Reshape square/wide/tall (B15)", 2934809, "-278 ps", "1.40x pruned BERT, 1.15x pruned ResNet"),
        ("  same, at 2.8 ns (batch 5)", 2660000, "-408 ps at 2.8 ns", "path 3.21 ns: net loss everywhere"),
        ("Reshape square/tall (Rev 21, batch 5)", 2248000, "-42 ps", "1.40x / 1.12x; per area 1.16x pruned BERT, 0.93x pruned ResNet"),
    ]
    for i, (n, a, t, b) in enumerate(opts):
        put(ws, 32 + i, [n, a, (f"=B{32 + i}/$B$32-1" if a else None), t, b],
            fill=(YELLOW if ("B15" in n or "2.8 ns" in n) else GREEN if "square/tall" in n else None))
    ws.column_dimensions["A"].width = 46
    for col in "BCD":
        ws.column_dimensions[col].width = 18
    ws.column_dimensions["E"].width = 70


def switch_sweep(ws):
    r = ws.max_row + 2
    put(ws, r, ["Measured on the RTL (B2, Rev 21, tb_switch.sv)"], BOLD)
    put(ws, r + 1, ["Measurement", "Cycles", None, None, None, None, None, None, "Meaning"], BOLD)
    put(ws, r + 2, ["Forced switch, all 16 config pairs", 0, None, None, None, None, None, None,
                    "Config + Benes routing are registers captured on start; the array is drained every GEMM anyway"])
    put(ws, r + 3, ["CPE-predicted switch in force after start", 9, None, None, None, None, None, None,
                    "CPE 7 + speculation 1 + config register 1, hidden under a 768-cycle operand load"])
    put(ws, r + 4, ["As % of a median layer", 0.0002, None, None, None, None, None, None,
                    "vs 0.7% for the 250-cycle estimate; ~11,000x below the look-ahead threshold"])
    put(ws, r + 5, ["Greedy gap at the measured cost (%)", 0.0, None, None, None, None, None, None,
                    "Greedy is exactly optimal; headline 1.0525x -> 1.0526x"], fill=GREEN)


def fill_streaming(ws):
    vals = {  # (row): per-tile off, per-tile on, amortised off, amortised on -- Rev 20 RTL
        5: (32424, 28782, 16696, 12635), 6: (28328, 24969, 16632, 12761), 7: (28328, 22881, 16696, 11395),
        8: (6174, 5422, 3306, 2472), 9: (5406, 5178, 3258, 2934), 10: (5406, 3954, 3306, 2052)}
    for r, (a, b, c, d) in vals.items():
        for col, v in zip("CDFG", (a, b, c, d)):
            ws[f"{col}{r}"] = v
    for col, v in zip("BCDE", (65536, 88286, 76784, 66571)):
        ws[f"{col}20"] = v
    for col, v in zip("BCDE", (30720, 34674, 32772, 31593)):
        ws[f"{col}21"] = v
    ws["A2"] = ("Source: results/amortise_rtl.csv (experiments/amortise_rtl.py), re-measured on the Rev 20 "
                "RTL (pipelined operand feed: +4 cycles per GEMM). 2.8M element checks, 0 errors.")


ALL = {  # row in 'All Results' -> new values for columns C..I (None keeps the cell)
    8: [None, "Greedy within 0.013% of the DP oracle at the 250-cycle estimate; EXACTLY optimal (0.000%) at "
              "the RTL-measured switch cost (B2)", None, None, None, None,
        "Holds at any realistic cost; the measured switch (<= 9 cycles) is 0.02% of a layer.", "§4.1, §4.3"],
    9: [None, "Look-ahead pays only above ~265% of layer latency; the RTL-measured switch is 0.02% -- ~11,000x below",
        None, None, None, None, "The threshold is a cost-model result; the switch cost is now measured.", "§4.2, §4.3"],
    25: [None, "Skip saving on real pruned slices at 16×16: ResNet-50 11.2% → 24.3%, BERT 12.2% → 25.2% "
               "(Rev 20 RTL; 24.8% / 25.7% before); +4.5% area, meets 2.5 ns", None, None, None, None, None, None],
    26: [None, "End to end, real ResNet slices: 88,286 → 66,571 cycles (1.33×), within 1.6% of the load; "
               "+2.6% area, meets 2.5 ns", None, None, None, None, None, None],
    40: ["Reconfigurable datapath is cheap at the slow corner",
         "PE array + Benes + reduction = 1.13 mm², 1.20× the whole systolic array (0.945 mm²); the two "
         "networks are 0.6% of VersaAccel, the CPE 2.4%", "Systolic array, same 256 MACs, 2.5 ns, slow corner",
         "★ Strong positive", "The flexibility hardware itself costs little; the extra area is the feed, "
         "schedule and buffer logic around the array.", "Answers 'what does flexibility cost?' with a "
         "measured, like-for-like number.", "Compare cores, not totals (B1d).", "§7.15"],
    41: ["Benes and reduction networks are tiny", "Benes 4,290 µm² (0.2%), reduction 7,861 µm² (0.4%) of "
         "VersaAccel at 2.5 ns", "Total VersaAccel area", "★ Strong positive",
         "The routing that makes the design reconfigurable is a negligible share of the chip.",
         "Measured in VersaAccel itself at the slow corner (run 1 inferred it from SIGMA).", None, "§7.15"],
    43: ["VersaAccel total area 1.98× the systolic array", "1.867 vs 0.945 mm² at 2.5 ns; 1.20× SIGMA "
         "(1.551)", "Systolic, SIGMA", "Caveat / limitation", "Feed and schedule logic (21.7%), bitmaps "
         "and buffers (15%) are what a fixed array does not need.", "Explained block by block, not hidden.",
         "Buffers would be SRAM in a real chip.", "§7.15"],
    44: ["Energy per MAC, compute phase", "Dense 4.20 pJ/MAC (systolic 1.89, SIGMA 12.78); 90% pruned 2.54 "
         "(1.32, 4.96); pruning saves VersaAccel 40% vs 30% for systolic", "Systolic, SIGMA on the same "
         "real operands", "Positive", "Costs ~2× the systolic array per MAC, but zero-skipping saves it "
         "more energy and cycles.", "Measured from real-operand activity over the compute phase only.",
         "SIGMA's 512-MAC test is pessimistic; ±~20% from unannotated flops.", "§7.15"],
    45: ["NEW (Rev 21): switching configuration costs ≤ 9 cycles, not 100–250", "Forced: 0 cycles for all "
         "16 pairs; CPE-predicted: 9 cycles, hidden under a 768-cycle load", "The 100–250-cycle estimate "
         "used by the scheduler", "★ Strong positive", "Reconfiguring between layers is essentially free "
         "on this RTL.", "Replaces the biggest remaining estimate with a measurement; greedy becomes exactly "
         "optimal.", "GEMM mode runs one dataflow (§7.9): this is the control cost.", "§4.3"],
}
NEW_52 = ["Synthesis", "VersaAccel reaches ~430 MHz, between the baselines", "Critical path 2.33 ns (~430 MHz), met at 2.4 ns; "
          "systolic ~475 MHz, SIGMA ~395 MHz; was ~180 MHz before the operand feed was pipelined",
          "Systolic and SIGMA at the same corner and constraints", "Positive", "Pipelining the operand feed "
          "made the PE multiply-accumulate the critical path at 2.5 ns, as in the systolic array.",
          "A clock comparable to fixed designs: flexibility does not cost frequency.", "At 2.0 ns the "
          "skip-schedule generator (2.33 ns) limits it.", "§7.14–§7.15"]
NEW_51 = ["Synthesis", "Reshaping pays in silicon only for weight-pruned Transformers", "Square + tall array: "
          "+20.6% area, −42 ps at 2.5 ns; per area 1.16× on pruned BERT, 0.93× on pruned ResNet. Three-shape "
          "array: +43–57% and misses 2.8 ns — a net loss everywhere", "Default VersaAccel", "Caveat / limitation",
          "Choosing tile orientation by where the zeros are is worth up to 1.40×, but the hardware to do it "
          "only pays where weight sparsity dominates.", "Found by synthesis and stated openly; it narrows "
          "claim 22 to a precise, defensible statement.", "Quote the per-area numbers with the speedup.", "§7.15, claim 22"]


def all_results(ws):
    for r, vals in ALL.items():
        for j, v in enumerate(vals):
            if v is not None:
                ws.cell(row=r, column=3 + j, value=v)
    put(ws, 54, [50] + NEW_51)
    put(ws, 55, [51] + NEW_52)
    for r in (54, 55):
        ws.cell(row=r, column=1).font = Font()
    ws.cell(row=37, column=9, value="Synthesised at the slow corner: 45,133 µm², 2.4% of VersaAccel (§7.15).")
    ws.cell(row=49, column=9, value="Confirmed at 200 inputs on two independent samples (B14): every number within "
            "0.6 pts. It is about the shared-operand skip mechanism, not the Gustavson dataflow. Independent support: "
            "ISQED 2026 (Chaitanya, Bhargav & Rao) finds its skipping gain shrinks from 5–32% on 4×4 tiles to 3–8% on "
            "a monolithic 16×16 array (their Figs. 9–10).")
    ws.cell(row=50, column=9, value="PRIOR ART: exact channel permutation with surrounding layers adjusted is Pool & "
            "Yu (NeurIPS 2021); block-zero reordering is GMR / VARA / SMaT. Closest: ISQED 2026 (Chaitanya, Bhargav & "
            "Rao) reorders the REDUCTION dimension inside each 4×4 tile with a hardware pre-processing block (+18% "
            "area) to trim the skew fill — a different axis and objective. Ours reorders OUTPUT CHANNELS across the "
            "network (residual / attention constraints, verified exact) to create whole skippable k-steps, with no "
            "hardware. Measured on the RTL (B13): accounting exact on 48 slices, 245,760 outputs correct; +7.5 ± 0.3 "
            "pts per image at 200 inputs × 2 samples (B14).")
    ws.cell(row=51, column=9, value="Synthesis (§7.15): a square + tall array costs +20.6% area — a net gain per "
            "area on pruned BERT (1.16×), a loss on pruned ResNet (0.93×); the three-shape array loses everywhere.")


TOP = {  # Top Highlights rows superseded by Rev 20-21
    6: ["NEW — Tile orientation follows the zeros (architectural, narrowed by synthesis)",
        "1.40× pruned BERT on the RTL's reshapeable array (wrong orientation 0.85×); square + tall costs +20.6% area, "
        "1.16× per area on pruned BERT, 0.93× on pruned ResNet",
        "Turns reconfigurability into a structure mechanism, and the synthesis result says exactly where it pays: "
        "weight-pruned Transformers. Honest scoping a reviewer trusts.",
        "Choosing each layer's tile orientation by which operand holds its zeros is worth up to 1.40×; built as a "
        "square + tall array it costs 20.6% area and pays per area on weight-pruned Transformers."],
    11: ["NEW — The fill was capping the skip saving; amortised in RTL",
         "Skip saving 11.2% → 24.3% (ResNet), 12.2% → 25.2% (BERT); +4.5% area. Streamed load 1.33× end to end, +2.6% area",
         "Turns a stated hardware limit into a verified, cheap fix; the limit was the implementation's, not the "
         "dataflow's. Exact cycle model, 0 errors in 3.7M checks.",
         "Pipelining tiles through the array pays the skew fill once per GEMM, roughly doubling the zero-skip saving on "
         "real pruned layers for 4.5% area; streaming activations hides compute behind the load (within 1.6%)."],
    13: ["Greedy is optimal; the switch cost is measured",
         "Switch ≤ 9 cycles on the RTL (vs a 100–250 estimate): greedy exactly optimal; look-ahead only above ~265% of a layer",
         "Removes the need for look-ahead hardware, with the switch cost measured rather than assumed.",
         "Switching configuration costs at most 9 cycles on the RTL, so a greedy policy is exactly optimal; look-ahead "
         "would need switches ~11,000× costlier."],
    15: ["Flexibility is cheap in silicon (slow corner, 45 nm)",
         "PE array + networks 1.20× the whole systolic array; Benes + reduction 0.6%, CPE 2.4%; ~430 MHz (systolic ~475, SIGMA ~395)",
         "Answers the reviewer's first question — what does reconfigurability cost? — with measured, like-for-like synthesis.",
         "At the 45 nm slow corner the reconfigurable datapath is 1.20× the area of an entire systolic array, its "
         "routing networks 0.6% of the design, and it runs at ~430 MHz."],
}


def tile_shape(ws):
    """Rows 5-24 were built (Rev 17) with the fixed-16x16 column doubled and the fit column
    scored inconsistently, which doubled every speedup on the sheet. Recompute D-F exactly as
    section 2.9 does: held-out skip cycles; FIT picks each layer's shape by calibration dense
    cycles, STRUCTURE by calibration skip cycles."""
    import pandas as pd
    d = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "results", "tile_shape.csv"))
    d = d[d.kind == "virtual"]
    order = ["bert_pruned90", "resnet50_pruned90", "resnet50_dense", "resnet50_nm24", "bert_dense"]
    r = 5
    for m in order:
        x = d[d.model == m]
        ref = x[(x.NR == 16) & (x.variant == "original")].skip.sum()
        for var in ("original", "wshared"):
            for cap in (None, 40):
                y = x[x.variant == var]
                if cap is not None:
                    y = y[(y.NR + y.NC) <= cap]
                fit = y.loc[y.groupby("layer").cal_dense.idxmin()].skip.sum()
                st = y.loc[y.groupby("layer").cal_skip.idxmin()].skip.sum()
                assert ws.cell(row=r, column=1).value == m, (r, m)
                for col, v in zip((4, 5, 6), (ref, fit, st)):
                    ws.cell(row=r, column=col, value=int(v)).font = copy.copy(BLUE)
                r += 1
    ws["A2"] = ("Source: results/tile_shape.csv (16 images / 24 sentences). Held-out skip cycles: fixed 16×16, and "
                "per-layer shapes chosen on calibration inputs by dimension FIT or by sparsity STRUCTURE. Corrected "
                "2026-11-19: an earlier build doubled the fixed-16×16 column. Matches PROJECT_REPORT §2.9.")
    for row in ws.iter_rows():
        for c in row:
            if isinstance(c.value, str) and c.value.startswith("Not yet measured"):
                c.value = ("Hardware cost (Genus, §7.15): a square + tall array costs +20.6% area and pays per area only "
                           "on weight-pruned Transformers (1.16× pruned BERT, 0.93× pruned ResNet); three shapes cost "
                           "+43–57% and lose everywhere.")


NEXT = [
    ("Skip the load (k-slice-aligned compression)",
     "Our pipelined design is now limited by loading data, not computing, so we'd store activations in a compressed "
     "format whose unit is the array's skip unit (the k-slice) and never send all-zero slices, cutting the load by "
     "roughly the 20–30% of k-slices that are all-zero on real ResNet layers.",
     "Attacks the real bottleneck: streamed ResNet runs within 1.6% of the load alone (Fill & Streaming sheet)",
     "Element-level formats (Eyeriss RLC, bitmap formats, SparTen); tile-edge-aligned version not found",
     "~1 day go/no-go from traces; then RTL", "Yes, one run"),
    ("Structure monitor (\"measure, don't predict\")",
     "Instead of the learned predictor (which matches a constant), a small popcount unit reads the zero bitmaps the "
     "hardware already builds during the load and picks the tile orientation or skip policy exactly, for each layer, "
     "with no training.",
     "Replaces the CPE (2.4% area) with a tiny exact unit; turns the negative predictor result into a design rule",
     "SparseDroop (bitmap popcount, for droop); SCALER, Misam (learned runtime choice); exact bitmap-driven choice not found",
     "2–3 days RTL", "Yes, short run"),
    ("Structure-aware cost-model term",
     "We'd replace the cost model's sparsity term (which we showed is wrong in both directions) with one computed from "
     "measured zero-structure statistics, validated against our cycle-exact RTL, so other cost-modelling work can use it.",
     "Cheap: data and RTL validation already exist; a reusable modelling contribution",
     "Sparseloop (density / assumed-structure models)", "~2 days", "No"),
    ("Grouped skipping",
     "We'd split each tile edge into small groups that skip zeros independently, aiming to get small-tile skip rates on "
     "a large array, and map the whole design space between a plain systolic array and SIGMA with synthesis cost at "
     "each group size.",
     "Resolves our own tile-size tension (§2.7); skip saving 37% at edge 4 vs 19% at edge 16 on ResNet",
     "S2Engine (per-PE), IBM US11669489 (per-row), SPOTS (whole array): frame as a design-space study",
     "~1 day go/no-go; then ~1–2 weeks RTL", "Yes, one batch"),
    ("Causal-attention skipping",
     "In decoder Transformers like OPT, the masked half of every attention matrix is known to be zero, so we'd skip those "
     "k-slices deterministically. Together with OPT's measured ReLU sparsity, that gives a positive Transformer result "
     "where per-layer selection currently gains nothing.",
     "Fixes the negative Transformer half of the story; OPT fc2 already shows 27–55% realisable skipping",
     "Block-sparse / masked attention kernels on GPUs (FlashAttention-style)", "~2–3 days analysis + RTL", "Optional"),
    ("Skip-or-gate energy",
     "Zeros that can't be skipped (their k-slice isn't entirely zero) would have their multiplier gated using the same "
     "bitmaps, saving energy, and we'd measure the split between skipped and gated zeros with one Genus power run.",
     "Completes the energy story: ~20% of steps skipped, ~30% more operands gateable",
     "Zero-gating is known (Eyeriss); the measured split is the contribution", "~2 days", "Yes, power run"),
]


def next_work(wb):
    name = "Proposed Next Work"
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(name)
    put(ws, 1, ["Proposed next work — new ideas to strengthen novelty"], TITLE)
    put(ws, 2, ["Ranked by expected value for the effort. Prior-art notes from the 2026-11 literature check; each needs a "
                "targeted search before it is built. None of these results exist yet."])
    put(ws, 4, ["Rank", "Idea", "One-line description (for the professor)", "Why it matters", "Prior art to check",
                "Effort", "Needs Genus?"], BOLD)
    for i, row in enumerate(NEXT):
        put(ws, 5 + i, [i + 1] + list(row), fill=(GREEN if i < 2 else None))
        ws.cell(row=5 + i, column=1).font = Font()
    put(ws, 12, ["Suggested order: go/no-go analyses for 1 and 2 first (about a day each, no RTL), then build the "
                 "one or two with the strongest numbers."])
    from openpyxl.styles import Alignment
    widths = {"A": 6, "B": 30, "C": 70, "D": 45, "E": 45, "F": 22, "G": 14}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for r in range(4, 11):
        for c in range(1, 8):
            ws.cell(row=r, column=c).alignment = Alignment(wrap_text=True, vertical="top")
    sm = wb["Summary"]
    for row in sm.iter_rows():
        for c in row:
            if c.value == "RTL Verification" and c.column == 1:
                r = c.row
                if sm.cell(row=r + 1, column=1).value != name:
                    sm.insert_rows(r + 1)
                    sm.cell(row=r + 1, column=1, value=name)
                    sm.cell(row=r + 1, column=3, value="Six proposed ideas to strengthen novelty, with a one-line "
                            "description, prior art to check, effort and whether Genus is needed.")
                return


def top(ws):
    for r, vals in TOP.items():
        for j, v in enumerate(vals):
            ws.cell(row=r, column=2 + j, value=v)


def summary(ws):
    ws["A2"] = ("Source: PROJECT_REPORT.md Rev 21 and results/*.csv (cost model: published model held to the MAC "
                "bound). Synthesis: Genus runs 3-4, slow corner. RTL: 11/11 benches pass on every build.")
    for r in range(5, 11):
        v = ws[f"B{r}"].value
        if isinstance(v, str):
            ws[f"B{r}"] = v.replace("$F$53", "$F$55")
    ws["A9"] = "Pending synthesis"
    ws["C9"] = "Waiting on Genus batch 5 (cost of the square + tall reshapeable array)."
    for row in ws.iter_rows(min_row=12, max_row=20):
        for c in row:
            if isinstance(c.value, str) and c.value.startswith("7. "):
                c.value = ("7. Flexibility is cheap where it lives: PE array + Benes + reduction is 1.20× the systolic "
                           "array, the networks 0.6%; VersaAccel runs at ~430 MHz (systolic ~475) and switching "
                           "configuration costs ≤ 9 cycles. Reshaping (+21%, square + tall) pays only on weight-pruned Transformers.")
    for row in ws.iter_rows():
        for c in row:
            if c.value == "Genus run-1 area/power/timing for the three designs, with derived ratios.":
                c.value = "Genus runs 3-4 (slow corner): Fmax, area by block, option costs, energy per MAC."


def main():
    wb = openpyxl.load_workbook(PATH)
    synthesis(wb["Synthesis"])
    switch_sweep(wb["Switch-Cost Sweep"])
    fill_streaming(wb["Fill & Streaming"])
    all_results(wb["All Results"])
    summary(wb["Summary"])
    top(wb["Top Highlights"])
    tile_shape(wb["Tile Shape"])
    next_work(wb)
    wb.save(PATH)
    print(f"updated {PATH}")


if __name__ == "__main__":
    main()
