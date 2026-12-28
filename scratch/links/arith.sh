#!/bin/bash
# Exact arithmetic of the raw numbers as inputs of all models (rows of the competition tables only). 1) definitions from the visible real rows: decimal grid of every column (grid3.py), periods of the last digits (kspec.py), fraction columns and hidden group sizes (hidn.py, hidg.py, hid3.py), exact relations between two and three columns (lines.py, trip.py) and with roots of counts (powr.py).
# 2) inputs of every cached row of every batch: h3, pg, tr, pw, f2; for the linked tables T36 T23 T06 the overlap with the sisters (lk7.py) and the whole-number rule (rul.py). 3) axjoin.py joins everything. Files that exist are kept.
# formulas of single tables (fo): momn.py (T14), t27in.py (T27), t17in.py (T17), t04in.py (T04).
# ONLY=1 ends after the inputs of step 2 (they need neither the links nor the row posterior).
# usage: LKPF=POSTERIOR.npz arith.sh LISTFILE|"z232:B z233:C .." LKF LKF5 OUT OUT5 [JOBS]
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; [ -n "$ONLY" ] || [ -e "$LKPF" ] || { echo "ERROR LKPF: file with the row posterior missing"; exit 1; }; export LKPF PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; J=${6:-4}; S=scratch/links; P=".venv/Scripts/python -W ignore $S"; X=${AXDIR:-$S/ax}; mkdir -p $X
[ -e "$1" ] && L=$(cat "$1") || L=$1; a=""; b=""; c=""; v=""; for q in $L; do n=${q%%:*}; n=${n#z}; case ${q##*:} in A) a=$a,$n; b=$b,$n; c=$c,$n;; B) b=$b,$n; c=$c,$n;; C) c=$c,$n;; M) a=$a,$n; b=$b,$n;; V) v=$v,$n;; esac; done; a=${a#,}; b=${b#,}; c=${c#,}; v=${v#,}
say() { echo "$(date '+%H:%M:%S') $*"; }
if [ ! -e $X/defs.done ]; then
 say "definitions"; $P/grid3.py && $P/kspec.py all > $X/kspec.log && $P/lines.py all > $X/lines.log && $P/hidn.py all > $X/hidn.log && $P/hidg.py all > $X/hidg.log && $P/hid3.py fit all $J && $P/trip.py fit all $J && $P/powr.py all $J > $X/powr.log && date > $X/defs.done || { echo "ERROR definitions"; exit 1; }
fi
TA=T13,T16,T26,T08,T28,T15,T30,T33,T38,T19; TB=T17,T31,T03,T25,T32; TC=T14,T27; TV=T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34
for g in "$TA $a" "$TB $b" "$TC $c" "$TV $v"; do set -- "$1" "$2" "$3" "$4" "$5" $g; [ -n "$7" ] || continue; say "inputs $6 | $7"
 for q in hid3:h3 pairg:pg trip:tr powin:pw fine2:f2; do $P/${q%%:*}.py $X/${q##*:} $6 $7 $J > $X/${q##*:}.log 2>&1 || { echo "ERROR ${q%%:*}"; tail -n 5 $X/${q##*:}.log; exit 1; }; done; done
# formulas of single tables: T14 skewness and quartile (momn.py, needs its simulated distributions once), T27 quartile, T17 mean, deviation and standard error, T04 share and entropy
say "formulas"; mkdir -p $X/fo; [ -e $S/mom/skew.npz ] || NUMBA_NUM_THREADS=${MOMTH:-9} $P/momn.py make 1500000 > $X/mom.log 2>&1 || { echo "ERROR momn.py make"; exit 1; }
for q in "momn $c" "t27in $c" "t17in $b" "t04in $v"; do set -- "$1" "$2" "$3" "$4" "$5" $q; [ -n "$7" ] || continue; $P/$6.py $X/fo $7 > $X/fo_$6.log 2>&1 || { echo "ERROR $6"; tail -n 5 $X/fo_$6.log; exit 1; }; done
[ -n "$ONLY" ] && { say "inputs done (ONLY)"; exit 0; }
if [ -n "$c" ]; then say "linked tables"; e=0; for T in T36 T23 T06; do for n in ${c//,/ }; do while [ $(jobs -r | wc -l) -ge $J ]; do sleep 1; done; { [ -e $X/ov/z${n}_$T.npy ] || LK5DIR=$3 LK7DIR=$X/ov $P/lk7.py $T $n; [ -e $X/ru/z${n}_$T.npy ] || RUIN=$3 RUOUT=$X/ru $P/rul.py $T $n; } > $X/k_${T}_$n.log 2>&1 & done; done; wait
 for T in T36 T23 T06; do for n in ${c//,/ }; do [ -e $X/ov/z${n}_$T.npy ] && [ -e $X/ru/z${n}_$T.npy ] || { echo "ERROR missing z${n}_$T"; tail -n 3 $X/k_${T}_$n.log; e=1; }; done; done; [ $e = 0 ] || exit 1; fi
say "join"; $P/axjoin.py "$L" $2 $3 $X $4 $5 && say "done"
