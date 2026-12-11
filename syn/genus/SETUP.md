# Synthesis and power setup (every number in §7.15–§7.16)

One flow for every design (`syn_genus.tcl`, driven by `run_genus.sh`).

| Item | Setting |
|:--|:--|
| Tool | Cadence Genus 21.10-p002_1 |
| Library | Cadence gsclib045 v4.8 (45 nm generic PDK): standard, HVT and LVT cells plus multibit DFFs, all at the same corner |
| Corner | `slow_vdd1v0` (slow process, 1.0 V) for every reported run |
| Wire model | physical library: LEF + QRC tech file (`gpdk045.tch`) |
| Clock | single clock `clk`; period 2.5 ns unless stated (Fmax sweeps: 2.0–2.6 ns) |
| Uncertainty / transition | 5% / 2% of the period |
| I/O delay | 20% of the period on every input and output |
| Input drive / output load | `INVX4` / 4 × `INVX1` input pin |
| Max transition | 15% of the period |
| Effort | `syn_generic` / `syn_map` / `syn_opt`, all medium; `tns_opto` on; no auto-ungroup |
| Clock gating | `CG=1` runs: `lp_insert_clock_gating true` (library ICG cells); every design compared with it on or every design with it off, never mixed |
| Flop merging | off (`optimize_merge_flops false`) for builds that cut the array (RESHAPE, GROUP), so the per-row select copies survive; on elsewhere (Genus default) |
| Area | `report_area`: cell area (reported) and net area (listed separately, not used in ratios) |
| Timing | worst slack and the 20 worst paths (`timing.rpt`); a design "meets" a period when worst slack ≥ 0 at that period |

## Power

| Item | Setting |
|:--|:--|
| Activity | VCD from cycle-exact RTL simulation (Icarus) of the same real operands for every design: a 32×8×64 GEMM, dense and 90% pruned (`experiments/make_activity.py`) |
| Window | compute phase only: from `din_valid`'s last fall to `dout_valid`'s last fall (`experiments/power_windows.py`), so load and drain are excluded identically for every design |
| Read-in | `read_stimulus` (fallback `read_vcd`) with the DUT scope; annotation coverage reported per run (`annotation_*.rpt`, flops annotated 58–98%) |
| Energy per MAC | total power × window ÷ 16,384 MACs |
| Unannotated nets | Genus default toggle rate; this is the main uncertainty, which is why coverage is quoted next to every energy figure |

## Known limits (state them in the paper)

- Synthesis only: no placement, routing or parasitic extraction beyond the QRC wire model.
- One process corner; 45 nm generic library, not a commercial node.
- Energy comes from one small GEMM (the operand buffers hold 32×8×64); model-level energy is item C1–C3 of `SUBMISSION_CHECKLIST.md`.
