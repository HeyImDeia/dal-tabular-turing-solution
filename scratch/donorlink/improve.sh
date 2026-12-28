#!/bin/bash
# THE IMPROVED FILE on top of a finished build of run_final.sh (same folder, nothing of it is changed or overwritten; same simulated data, no new kind of model). New are
#  (1) sister: for the linked tables T36 T23 T06 the densities per column are computed once more with the real rows of the linked tables in the context (sisq.sh, exact category maps), as further inputs of all models of these tables; these models are trained again (set KS, attribution with four folds)
#  (2) refold: a test row that never was a source of simulated copies is scored by the attribution models of all folds instead of one (refold.py, no training)
#  (3) rows per generator from the exact rule and less weight for generators that are not present (final2.sh)
# usage: improve.sh NAME BASE [sister|lists|trees|nets|refold|last] ; NAME = new file, BASE = finished file of run_final.sh in this folder (NX18). Without a step all steps run; every step leaves a done file in logs/ and finished files are kept, so the same command goes on after an interruption. Steps started by hand side by side are fine as long as the graphics card has room (16 GB) and their inputs are finished (sister before lists, lists before trees and nets, all before last).
# env KS (R: set letter of the new models of the linked tables), TW ("-": tables with world nets as a further part, see final2.sh; tested and left out, no gain on the labelled rows)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; L=$D/logs; K=scratch/links; PY=".venv/Scripts/python -W ignore"; N=$1; B=$2; O=${3:-all}; KS=${KS:-R}; [ -n "$N" ] && [ "$KS" != F ] && [ -s $D/post10_${B}c.npz ] || { echo "usage or base file missing"; exit 1; }
# batches that hold the linked tables ; table groups as in mklists.py
ZK=$(tr -s ' \r' '\n\n' < $D/final_stage2.txt | sed -n 's/^z\([0-9]*\):[ABC]$/\1/p' | paste -sd,); T3=T36,T23,T06; TV=T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34; TA=T38,T15,T30,T13,T28,T16,T26,T08,T33,T19; TCB=T27,T14,T17,T25,T31,T03,T32
say() { echo "$(date '+%m-%d %H:%M:%S') $N: $*" >> $L/final.log; }
step() { n=$KS$1; shift; [ -e $L/final_$n.done ] && return; say "start $n"; if "$@" >> $L/final_$n.log 2>&1; then date > $L/final_$n.done; say "end $n"; else say "ERROR $n"; exit 1; fi; }
sister() { bash $K/sisq.sh "T36 T23 T06" $ZK && $PY $K/sisjoin.py $T3 $ZK && LKDIR=$K/lkz5 POST=$D/final_$B.npz $PY $K/realshift.py 235 $T3 7 > $K/logs/sister_check.txt; cat $K/logs/sister_check.txt; [ "$(grep -c "mean KS statistic.*above: 0 " $K/logs/sister_check.txt)" = 3 ]; }
lists() { ONLY=$T3 FA=4 FREE=1 CWP=${B}c LKDIR=$K/lkz LK5DIR=$K/lkz5 $PY $D/mklists.py $KS $D/final_stage2.txt k2 1 1,2 1; }
train() { bash $D/sidelist.sh lists/${KS}_$1.txt; ! ls $L/??${KS}[1-9][kcbav].failed 2>/dev/null; }
refold() { export PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.3,garbage_collection_threshold:0.6; $PY $D/refold.py TXF1 NSF1,NSF2 $TCB,$TA,$TV; }
# one tag per part: every table gets the newest model it has
last() { local p="$PY $K/pickp.py"; $p TXX$KS "TX${KS}1|TXF1f" && $p NSX${KS}1 "NS${KS}1|NSF1f" && $p NSX${KS}2 "NS${KS}2|NSF2f" && $p DXX$KS "DX${KS}1|DXF1" && $p NDX$KS "ND${KS}1|NDF1" && TW=${TW:--} AP="TXX$KS*1+NSX${KS}1*.5+NSX${KS}2*.5" DP="DXX$KS*1+NDX$KS*1" bash $D/final2.sh $N $B; }
case $O in
 all) step sister sister; step lists lists; ( step trees train x ) & ( step nets train gpu ) & wait; for s in trees nets; do [ -e $L/final_$KS$s.done ] || exit 1; done; step refold refold; step last_$N last;;
 sister) step sister sister;; lists) step lists lists;; trees) step trees train x;; nets) step nets train gpu;; refold) step refold refold;; last) step last_$N last;;
 *) echo "unknown step $O"; exit 1;;
esac
