# ============================================================
# syn_genus.tcl - one Genus script for every run (B1a-B1g, B15, B10, B12)
# Target: gsclib045 (45nm), the flow of syn_versaaccel.tcl,
# with the Run-1 problems fixed:
#   - slow corner, not fast_vdd1v2                         (B1b)
#   - power from simulated activity (VCD), not vectorless  (B1c)
#   - RTL design variants via defines                      (B15, B10, B12)
#   - every run writes to its own folder, nothing is overwritten
#
# Interactive (csh -> source cshrc_new -> genus):
#     set DESIGN versaaccel_top ; set VARIANT default ; set CLK_PERIOD 2.5
#     source syn_genus.tcl
# Batch: see run_genus.sh, which sets the same names as environment variables.
#
#   DESIGN      versaaccel_top | systolic_top | sigma_top
#   VARIANT     default | reshape | reshape_tall | amortise | amortise_stream |
#               gate (idea 6, skip-or-gate) | monitor (idea 2, reshape_tall + monitor) |
#               group (idea 4, grouped skipping, two groups of 8) |
#               group_amortise (idea 4 with fill amortisation) | cload (idea 1)
#   CG          1 = let Genus insert clock gating (lp_insert_clock_gating); the
#               tag gets _cg. Needed for VERSAACCEL_GATE's held accumulator to
#               save anything, so it is run for default and gate alike.
#               (versaaccel_top only)
#   CLK_PERIOD  ns, default 2.5
#   OUTDIR      results folder, default OUTPUT_r20 (the run after the RTL was
#               pipelined; the first batch's OUTPUT/ is left alone)
#   CORNER      slow_vdd1v0 (default) | slow_vdd1v2 | fast_vdd1v2 ...
#   POWER       1 = also report power from the two VCDs (default builds only)
#   VCDSET      full (whole testbench) | compute (compute phase only, from
#               experiments/power_windows.py -- the comparable one)
# ============================================================

# ---- the technology library: EDIT if it moves ----
if {[info exists ::env(PDK_DIR)]} {
  set PDK_DIR $::env(PDK_DIR)      ;# folder that holds gsclib045_all_v4.8
} else {
  set PDK_DIR /path/to/pdk
}
# ---- the RTL and activity files are found relative to this folder (Genus
# runs in syn/genus -- run_genus.sh cds there), so the project can be
# unzipped anywhere ----
set GENUS_DIR [file normalize [pwd]]
set rtlDir    [file normalize $GENUS_DIR/../../idea2_veriflex/rtl]
set vcdDir    $GENUS_DIR/activity
if {![file exists $rtlDir/versaaccel_rtl/versaaccel_top.sv]} {
  error "RTL not found at $rtlDir -- run Genus from <project>/syn/genus"
}

# ---- run parameters: Tcl variable, else environment, else default ----
foreach {name dflt} {DESIGN versaaccel_top VARIANT default CLK_PERIOD 2.5
                     CORNER slow_vdd1v0 POWER 0 OUTDIR OUTPUT_r20 VCDSET full CG 0
                     WINSET ""} {
  if {![info exists $name]} {
    if {[info exists ::env($name)]} { set $name $::env($name) } else { set $name $dflt }
  }
}

switch $VARIANT {
  default         { set defs {SYNTHESIS} }
  reshape         { set defs {SYNTHESIS VERSAACCEL_RESHAPE} }
  reshape_tall    { set defs {SYNTHESIS VERSAACCEL_RESHAPE_TALL} }
  amortise        { set defs {SYNTHESIS VERSAACCEL_AMORTISE} }
  amortise_stream { set defs {SYNTHESIS VERSAACCEL_AMORTISE VERSAACCEL_STREAM} }
  gate            { set defs {SYNTHESIS VERSAACCEL_GATE} }
  monitor         { set defs {SYNTHESIS VERSAACCEL_RESHAPE_TALL VERSAACCEL_MONITOR} }
  group           { set defs {SYNTHESIS VERSAACCEL_GROUP} }
  group_amortise  { set defs {SYNTHESIS VERSAACCEL_GROUP VERSAACCEL_AMORTISE} }
  cload           { set defs {SYNTHESIS VERSAACCEL_CLOAD} }
  tall_sched2     { set defs {SYNTHESIS VERSAACCEL_RESHAPE_TALL VERSAACCEL_SCHED2} }
  best            { set defs {SYNTHESIS VERSAACCEL_AMORTISE VERSAACCEL_CLOAD VERSAACCEL_RESHAPE_TALL VERSAACCEL_MONITOR} }
  amortise_reshape { set defs {SYNTHESIS VERSAACCEL_AMORTISE VERSAACCEL_RESHAPE} }
  amortise_tall   { set defs {SYNTHESIS VERSAACCEL_AMORTISE VERSAACCEL_RESHAPE_TALL} }
  zgate           { set defs {SYNTHESIS SYSTOLIC_ZGATE} }
  default { error "VARIANT must be default | reshape | reshape_tall | amortise | amortise_stream | gate | monitor | group | group_amortise | cload | tall_sched2 | best | amortise_reshape | amortise_tall | zgate" }
}
if {$DESIGN ne "versaaccel_top" && $VARIANT ne "default" &&
    !($DESIGN eq "systolic_top" && $VARIANT eq "zgate")} {
  error "variants exist only for versaaccel_top (and zgate for systolic_top)"
}

set TAG ${DESIGN}_${VARIANT}_${CORNER}_${CLK_PERIOD}ns[expr {$CG ? "_cg" : ""}]
set OUT $OUTDIR/$TAG
file mkdir $OUT
puts "======================================="
puts " RUN $TAG   defines: $defs"
puts " Hostname : [info hostname]"
puts "======================================="

# ============================================================
# LIBRARIES -- same corner for all designs
# ============================================================
set libDir [list \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045/timing     \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045_hvt/timing \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045_lvt/timing ]
set libList [list ${CORNER}_basicCells.lib ${CORNER}_multibitsDFF.lib \
                  ${CORNER}_basicCells_hvt.lib ${CORNER}_basicCells_lvt.lib]
foreach l $libList {
  set found 0
  foreach d $libDir { if {[file exists $d/$l]} { set found 1 } }
  if {!$found} {
    puts "ERROR: $l not found. Corners available:"
    foreach d $libDir { puts "  $d: [lsort [glob -nocomplain -tails -directory $d *basicCells*.lib]]" }
    error "set CORNER to one of the corners listed above (slow_* preferred)"
  }
}

set_db init_lib_search_path $libDir
set_db init_hdl_search_path [list ${rtlDir}/common ${rtlDir}/versaaccel_rtl \
                                  ${rtlDir}/sigma_baseline ${rtlDir}/systolic_baseline]
set_db max_cpus_per_server 8
set_db information_level 9
set_db tns_opto true
read_libs $libList
read_physical -lefs [list \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045/lef/gsclib045_tech.lef          \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045/lef/gsclib045_macro.lef         \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045/lef/gsclib045_multibitsDFF.lef  \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045_hvt/lef/gsclib045_hvt_macro.lef \
  ${PDK_DIR}/gsclib045_all_v4.8/gsclib045_lvt/lef/gsclib045_lvt_macro.lef ]
set_db qrc_tech_file ${PDK_DIR}/gsclib045_all_v4.8/gsclib045_tech/qrc/qx/gpdk045.tch

# ============================================================
# RTL -- the defines go on EVERY file, package included
# ============================================================
switch $DESIGN {
  versaaccel_top {
    set rtlList [list \
      ${rtlDir}/common/versaaccel_pkg.sv                  \
      ${rtlDir}/versaaccel_rtl/benes_switch.sv            \
      ${rtlDir}/versaaccel_rtl/distribution_network.sv    \
      ${rtlDir}/versaaccel_rtl/reduction_network.sv       \
      ${rtlDir}/versaaccel_rtl/processing_element.sv      \
      ${rtlDir}/versaaccel_rtl/pe_array.sv                \
      ${rtlDir}/versaaccel_rtl/config_prediction_engine.sv \
      ${rtlDir}/versaaccel_rtl/phase_fsm.sv               \
      ${rtlDir}/versaaccel_rtl/speculation_unit.sv        \
      ${rtlDir}/versaaccel_rtl/nm_routing_rom.sv          \
      ${rtlDir}/versaaccel_rtl/versaaccel_top.sv          ]
    set vcdInst tb_regroup/dut
  }
  systolic_top {
    set rtlList [list ${rtlDir}/common/versaaccel_pkg.sv \
                      ${rtlDir}/systolic_baseline/systolic_top.sv]
    set vcdInst tb_systolic_golden/dut
  }
  sigma_top {
    set rtlList [list \
      ${rtlDir}/common/versaaccel_pkg.sv               \
      ${rtlDir}/versaaccel_rtl/benes_switch.sv         \
      ${rtlDir}/versaaccel_rtl/distribution_network.sv \
      ${rtlDir}/versaaccel_rtl/reduction_network.sv    \
      ${rtlDir}/sigma_baseline/sigma_top.sv            ]
    set vcdInst tb_sigma_golden/dut
  }
  default { error "DESIGN must be versaaccel_top | systolic_top | sigma_top" }
}
set defFlags {}
foreach d $defs { lappend defFlags -define $d }
read_hdl -language sv {*}$defFlags $rtlList
elaborate $DESIGN
set_top_module $DESIGN
# Rev 22 batch 10/11: the per-row/column copies of the reshape cut select
# (split_a/split_b) exist only to split a fanout tree. Batch 10 tried
# `preserve` on them after elaborate, which Genus refuses on unmapped instances
# (TUI-210), and the 16 copies were merged back into split_a_reg[0]. Builds
# that cut the array therefore turn equivalent-flop merging off; the count is
# checked after synthesis (SPLITCHECK line).
set SPLIT_BUILD [expr {$DESIGN eq "versaaccel_top" && [regexp {RESHAPE|GROUP} $defs]}]
if {$SPLIT_BUILD} {
  if {[catch {set_db optimize_merge_flops false} m]} {
    puts "ERROR: optimize_merge_flops not set ($m) -- split copies may merge"
  } else { puts "NOTE: optimize_merge_flops false (split_a/split_b copies kept)" }
}

# ============================================================
# CONSTRAINTS -- identical for every design (as Run 1)
# ============================================================
set CLK_NAME clk
create_clock -name $CLK_NAME -period $CLK_PERIOD [get_ports clk]
set_clock_uncertainty [expr {0.05 * $CLK_PERIOD}] [get_clocks $CLK_NAME]
set_clock_transition  [expr {0.02 * $CLK_PERIOD}] [get_clocks $CLK_NAME]
set_false_path -from [get_ports rst_n]
set IO_DELAY [expr {0.20 * $CLK_PERIOD}]
set ALL_IN [remove_from_collection [all_inputs] [get_ports "clk rst_n"]]
set_input_delay  -clock $CLK_NAME $IO_DELAY $ALL_IN
set_output_delay -clock $CLK_NAME $IO_DELAY [all_outputs]
set_driving_cell -lib_cell INVX4 $ALL_IN
set_load [expr {4 * [load_of [get_lib_pins */INVX1/A]]}] [all_outputs]
set_max_transition [expr {0.15 * $CLK_PERIOD}] [current_design]
check_design -unresolved > $OUT/check_design.rpt

# ============================================================
# SYNTHESISE (hierarchy kept: per-block area is the point)
# ============================================================
set_db auto_ungroup none
if {$CG} {
  # Clock gating: every register with an enable (the PE accumulators above
  # all) gets an integrated clock-gating cell from the library.
  if {[catch {set_db lp_insert_clock_gating true} m]} { puts "NOTE: clock gating not enabled ($m)" }
}
set_db syn_generic_effort medium
set_db syn_map_effort     medium
set_db syn_opt_effort     medium
syn_generic
syn_map
syn_opt
if {$SPLIT_BUILD} {
  set nSplit [llength [get_db insts -if {.name == split_a_reg*}]]
  puts "SPLITCHECK split_a copies after synthesis: $nSplit (want 16)"
}

# ============================================================
# REPORTS
# ============================================================
report_area                 > $OUT/area.rpt
report_area -depth 3        > $OUT/area_hier.rpt
report_gates -power         > $OUT/gates.rpt
report_timing -max_paths 20 > $OUT/timing.rpt
report_qor                  > $OUT/qor.rpt
report_power                > $OUT/power_vectorless.rpt
# report_summary needs time_info checkpoints this flow does not record; it aborted
# every run of the first batch here, so it is skipped rather than allowed to stop the run.
catch { report_summary -directory $OUT/summary }

if {$DESIGN eq "versaaccel_top"} {
  # B2: paths through the reconfiguration logic (speculation unit, CPE, Benes control)
  foreach {label pat} {spec *spec/* cpe *cpe/* dist *dist_net/*} {
    if {[catch {report_timing -through [get_db hpins $pat] -max_paths 10 > $OUT/timing_$label.rpt} msg]} {
      puts "NOTE: no timing through $pat ($msg)"
    }
  }
}

# B1c: power from real operand activity -- the builds that have their own VCDs
# (make_activity.py [--gate | --batch9]): default (all three designs), and the
# VersaAccel gate, amortise and best builds
if {$POWER && [lsearch -exact {default gate amortise best amortise_reshape amortise_tall zgate} $VARIANT] >= 0} {
  set short [string map {_top ""} $DESIGN]
  if {$VARIANT ne "default"} { set short ${short}_$VARIANT }
  # *_fixed (batch 10, best only): the monitor's pick forced, no monitor walk.
  # Batch 12: make_activity.py --batch12 writes activity/<short>.windows, one
  # window name per line (sparsity, geometry, shape, skip on/off); use it if present.
  # Batch 14: WINSET=_b14 reads <short>_b14.windows, a subset, instead.
  set wins {dense pruned90 dense_fixed pruned90_fixed}
  if {[file exists $vcdDir/${short}${WINSET}.windows]} {
    set fh [open $vcdDir/${short}${WINSET}.windows]; set wins [split [string trim [read $fh]] "\n"]; close $fh
  }
  foreach w $wins {
    set sfx [expr {$VCDSET eq "compute" ? "_compute" : ""}]
    set vcd $vcdDir/${short}_${w}${sfx}.vcd
    if {![file exists $vcd]} {
      if {![string match *_fixed $w]} { puts "NOTE: $vcd missing -- power skipped" }
      continue
    }
    if {[catch {read_stimulus -file $vcd -dut_instance $vcdInst -format vcd} m1]} {
      if {[catch {read_vcd -vcd_scope $vcdInst $vcd} m2]} {
        puts "ERROR: could not read $vcd\n  read_stimulus: $m1\n  read_vcd: $m2"
        continue
      }
    }
    catch { report_sdb_annotation > $OUT/annotation_$w$sfx.rpt }
    report_power                          > $OUT/power_$w$sfx.rpt
    report_power -by_hierarchy -levels 2  > $OUT/power_hier_$w$sfx.rpt
  }
}

catch { write_hdl > $OUT/${DESIGN}_netlist.v }
catch { write_sdc > $OUT/${DESIGN}.sdc }
catch { write_db -to_file $OUT/${TAG}.db }

if {[catch {set slack [get_db [report_timing -max_paths 1 -collection] .slack]}]} {
  if {[catch {set slack [get_db current_design .slack]}]} { set slack "see_timing.rpt" }
}
if {[catch {set area  [get_db [current_design] .area]}]} { set area "see_area.rpt" }
# .area is cells + wire-load net area; the report quotes cell area, so take it
# from the top row of area.rpt (batch 12 found the two mixed up).
set cell_area "see_area.rpt"
if {![catch {open $OUT/area.rpt} fa]} {
  foreach line [split [read $fa] "\n"] {
    if {[regexp "^${DESIGN}\\s+\\d+\\s+(\\S+)" $line -> ca]} { set cell_area $ca; break }
  }
  close $fa
}
set fh [open $OUTDIR/SUMMARY.txt a]
puts $fh "$TAG cell_area=$cell_area total_area=$area slack=$slack"
close $fh
puts "SUMMARY $TAG cell_area=$cell_area total_area=$area slack=$slack"

# Marker the runner checks: the run reached the end.
close [open $OUT/DONE w]
