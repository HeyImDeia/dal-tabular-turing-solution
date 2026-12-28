#!/bin/bash
# TRAINING AND LAST STEP of the next improved file (after more.sh sim, more2.sh follow, more2.sh check and more3.sh cls in the same folder): all models once more on the old and the new batches together, with the inputs of the text columns. Same kinds of models and settings as before (mklists.py); nothing of the finished files is changed.
# usage: more4.sh NAME [join|lists|trees|nets|last|all] ; env BASE (NX18 = finished build of run_final.sh whose composition is used, as for NX19), ADD (folders of further inputs, clsjoin.py), S35 (S = set letter of the 35 tables without linked partners), S3T (W = set letter of T36 T23 T06, four folds as in improve.sh), LW LWK (weight of the further real rows of a batch in class 0 of its detector rows, LSW in xgf.py / mlpm.py, for the 35 / the 3 tables; default none), KL WK (context models as a further part of the attribution, final2.sh)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; L=$D/logs; K=scratch/links; PY=".venv/Scripts/python -W ignore"; N=$1; O=${2:-all}; B=${BASE:-NX18}; U=${S35:-S}; SK=${S3T:-W}; unset SS;   # SS and MIX are also settings of the trainers (xgf.py, mlpm.py) with another meaning
 [ -n "$N" ] && [ -s $D/post10_${B}c.npz ] || { echo "usage or base file missing"; exit 1; }
T3=T36,T23,T06; R35=T27,T14,T17,T25,T31,T03,T32,T38,T15,T30,T13,T28,T16,T26,T08,T33,T19,T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34; BL=$L/all_$N.list
say() { echo "$(date '+%m-%d %H:%M:%S') $N: $*" >> $L/final.log; }
step() { n=$N$1; shift; [ -e $L/final_$n.done ] && return; say "start $n"; if "$@" >> $L/final_$n.log 2>&1; then date > $L/final_$n.done; say "end $n"; else say "ERROR $n"; exit 1; fi; }
join() { cat $D/final_stage2.txt $D/final_stage3.txt | tr -s ' \r' '\n\n' | grep . > $BL; for q in $(cat $BL); do [ -e $L/${q%%:*}.cache.done ] || { echo "batch ${q%%:*} is not finished"; return 1; }; done
 NEED=${NEED35-T15,T32,T03} $PY $K/clsjoin.py $BL lkx lkw $R35 && NEED=${NEED3-T23,T06} $PY $K/clsjoin.py $BL lkz lkw $T3 && NEED=${NEED3-T23,T06} $PY $K/clsjoin.py $BL lkz5 lkw5 $T3; }
lists() { LSW=${LW:-} ONLY=$R35 FA=2 FREE=1 CWP=${B}c LKDIR=$K/lkw LK5DIR=$K/lkw5 $PY $D/mklists.py $U $BL k2 1 1,2 1 && LSW=${LWK:-} ONLY=$T3 FA=4 FREE=1 CWP=${B}c LKDIR=$K/lkw LK5DIR=$K/lkw5 $PY $D/mklists.py $SK $BL k2 1 1,2 1; }
train() { unset MIX; bash $D/sidelist.sh lists/${SK}_$1.txt; bash $D/sidelist.sh lists/${U}_$1.txt; local f=$(ls $L/??${U}[1-9][kcbav].failed $L/??${SK}[1-9][kcbav].failed 2>/dev/null); [ -z "$f" ] || { echo "failed: $f"; return 1; }; }   # not the exit code of ls: it is an error already when only one of the two sets has no such file
last() { local p="$PY $K/pickp.py"; $p TXX$N "TX${SK}1|TX${U}1" && $p NSX${N}1 "NS${SK}1|NS${U}1" && $p NSX${N}2 "NS${SK}2|NS${U}2" && $p DXX$N "DX${SK}1|DX${U}1" && $p NDX$N "ND${SK}1|ND${U}1" && TW=- AP="TXX$N*1+NSX${N}1*.5+NSX${N}2*.5" DP="DXX$N*1+NDX$N*1" bash $D/final2.sh $N $B; }
case $O in
 all) step join join; step lists lists; ( step trees train x ) & ( step nets train gpu ) & wait; for s in trees nets; do [ -e $L/final_$N$s.done ] || exit 1; done; step last last;;
 join) step join join;; lists) step lists lists;; trees) step trees train x;; nets) step nets train gpu;; last) step last last;;
 *) echo "unknown step $O"; exit 1;;
esac
