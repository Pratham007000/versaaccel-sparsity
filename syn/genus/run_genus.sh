#!/usr/bin/env bash
# run_genus.sh -- Genus batch 16 (pre-submission): bidirectional build after the index fix.
#
#   csh ; source ~/cshrc_new          (puts genus on PATH)
#   cd <this folder: project/syn/genus>
#   nohup bash run_genus.sh >& OUTPUT_r33.log &
#
# Batch 15 showed the per-PE growth of the reshaping builds was the clear-wavefront
# modulo (r % span); with (r & mask) square + tall fell from +26.3% to +14.3%.
# The bidirectional build (square / 8x32 / 32x8, VARIANT amortise_reshape) was
# last synthesised before the fix (batch 12: +52.1%, -15.5 ps at 2.5 ns).
# This batch re-measures it on the fixed RTL. Area only (no power).
#
# Runs, in order of importance (each ~1-1.5 h; the first alone answers it):
#   1. bidirectional, 2.5 ns   -- vs fixed 2.5 ns (batch 13/15: 2.032 mm2)
#   2. bidirectional, 2.7 ns   -- vs fixed 2.7 ns (batch 14: 1.793 mm2)
# Results: OUTPUT_r33/.
set -u
cd "$(dirname "$0")"
command -v genus >/dev/null || { echo "genus not on PATH -- source ~/cshrc_new first"; exit 1; }
: "${OUTDIR:=OUTPUT_r33}"
: "${CORNER:=slow_vdd1v0}"

miss=0
R=../../idea2_veriflex/rtl
for f in $R/common/versaaccel_pkg.sv $R/versaaccel_rtl/versaaccel_top.sv \
         $R/versaaccel_rtl/cpe_weights_rom.svh $R/versaaccel_rtl/pe_array.sv \
         $R/systolic_baseline/systolic_top.sv $R/sigma_baseline/sigma_top.sv syn_genus.tcl \
         activity/versaaccel_amortise_tall_b14.windows activity/versaaccel_amortise_b14.windows; do
  [ -f "$f" ] || { echo "MISSING: $(pwd)/$f"; miss=1; }
done
for s in versaaccel_amortise_tall_b14 versaaccel_amortise_b14; do
  [ -f activity/$s.windows ] || continue
  while read -r w; do
    [ -z "$w" ] && continue
    [ -f "activity/${s%_b14}_${w}_compute.vcd" ] || { echo "MISSING VCD: activity/${s%_b14}_${w}_compute.vcd"; miss=1; }
  done < activity/$s.windows
done
grep -q "One product per PE" $R/systolic_baseline/systolic_top.sv || { echo "OLD systolic_top.sv (zero-gating fix missing)"; miss=1; }
grep -q "amortise_reshape" syn_genus.tcl || { echo "OLD syn_genus.tcl (no amortise_reshape variant)"; miss=1; }
grep -q "WINSET" syn_genus.tcl || { echo "OLD syn_genus.tcl (no WINSET)"; miss=1; }
grep -q "cell_area" syn_genus.tcl || { echo "OLD syn_genus.tcl (SUMMARY without cell area)"; miss=1; }
grep -q "windows" syn_genus.tcl || { echo "OLD syn_genus.tcl (does not read .windows)"; miss=1; }
grep -q "SPLITCHECK" syn_genus.tcl || { echo "OLD syn_genus.tcl (no SPLITCHECK)"; miss=1; }
grep -q "mask_c" $R/versaaccel_rtl/versaaccel_top.sv || { echo "OLD versaaccel_top.sv (batch 15 mask fix missing)"; miss=1; }
grep -q "% span" $R/versaaccel_rtl/versaaccel_top.sv && { echo "versaaccel_top.sv still has % span"; miss=1; }
[ "$miss" = 0 ] || { echo "Preflight failed -- nothing started."; exit 1; }
echo "Preflight OK: batch 16 (bidirectional, mask-fix RTL), scripts present."
mkdir -p "$OUTDIR/logs"

synth() {   # design variant period power cg
  local tag="$1_$2_${CORNER}_$3ns"
  [ "$5" = 1 ] && tag="${tag}_cg"
  if [ -f "$OUTDIR/$tag/DONE" ]; then echo "skip $tag (done)"; return; fi
  echo "=== $tag  ($(date +%H:%M)) ==="
  WINSET=_b14 DESIGN=$1 VARIANT=$2 CLK_PERIOD=$3 POWER=$4 CG=$5 VCDSET=compute CORNER=$CORNER \
    OUTDIR=$OUTDIR genus -batch -files syn_genus.tcl -log "$OUTDIR/logs/$tag" > "$OUTDIR/logs/$tag.out" 2>&1
  grep SUMMARY "$OUTDIR/logs/$tag.out" | tail -1 || echo "  no SUMMARY -- see $OUTDIR/logs/$tag.out"
  grep -m1 "^Error.*VLOGPT" "$OUTDIR/logs/$tag.out" && echo "  ^ Genus parse error in $tag -- the other runs continue"
}

synth versaaccel_top amortise_reshape 2.5 0 1
synth versaaccel_top amortise_reshape 2.7 0 1

grep -hE "SPLITCHECK|optimize_merge_flops" "$OUTDIR"/logs/*.out 2>/dev/null
echo; echo "=== $OUTDIR/SUMMARY.txt ==="; cat "$OUTDIR/SUMMARY.txt" 2>/dev/null
echo "Zip $OUTDIR/ (without *.db and *_netlist.v) and send it back."
