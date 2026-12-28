#!/bin/bash
# INPUTS OF THE EXTRA BATCHES (more.sh) that come after the evidence, with the same programs and the same weights of the test rows (k2) as in the finished build: comparison with the linked tables and exact arithmetic (links.sh, lk5run.sh, arith.sh as in train_final.sh links), densities with the sister context for T36 T23 T06 (sisq.sh, sisjoin.py as in improve.sh sister). Only files of the new batches are written.
# STAGE=4: the batches of final_stage4.txt
# usage: more2.sh follow   batch after batch as soon as its rows and source rows are there (low priority, side by side with more.sh) ; more2.sh check   training reals against unseen reals for one new V and one new A batch (checkin.sh)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; L=$D/logs; K=scratch/links; G=${STAGE:-3}; F=$D/final_stage$G.txt; P2=$D/post10_k2.npz; T3="T36 T23 T06"
say() { echo "$(date '+%m-%d %H:%M:%S') more2: $*" >> $L/final.log; }
one() { q=$1; n=${q%%:*}; n=${n#z}
 nice -n 10 bash $K/links.sh "$q" $P2 $K/lkf 2 && LKPF=$P2 nice -n 10 bash $K/lk5run.sh "$q" $K/lkf $K/lkf5 2 4 && LKPF=$P2 nice -n 10 bash $K/arith.sh "$q" $K/lkf $K/lkf5 $K/lkx $K/lkx5 ${AJ:-3} || return 1
 case ${q##*:} in A|B|C) bash $K/sisq.sh "$T3" $n && .venv/Scripts/python -W ignore $K/sisjoin.py ${T3// /,} $n || return 1;; esac; }
follow() {
 [ -e $K/logs/nx18_ax ] || { mkdir -p $K/logs/nx18_ax && cp -p $K/ax/*.log $K/logs/nx18_ax/; }
 for q in $(cat $F); do z=${q%%:*}; [ -e $L/$z.links.done ] && continue
  until [ -e $L/$z.cache.done ] && grep -q "all done ${z#z}:" $L/par.log; do [ -e $L/fq$G.end ] && [ ! -e $L/$z.cache.done ] && { say "end follow (stopped before $z)"; return 0; }; sleep 20; done
  say "start inputs $z"; if one $q >> $L/more2_$z.log 2>&1; then date > $L/$z.links.done; say "end inputs $z"; else say "ERROR inputs $z"; return 1; fi; done; say "end follow"; }
check() { [ -e $K/logs/nx18_checkin ] || { mkdir -p $K/logs/nx18_checkin && cp -p $K/logs/checkin.* $K/logs/nx18_checkin/; }; LKPF=$P2 ZV=${ZV:-251} ZA=${ZA:-250} bash $K/checkin.sh $K/lkx $K/lkx5 > $L/more2_check.txt 2>&1 && say "check of the inputs: $(tail -1 $L/more2_check.txt)" || { say "ERROR check, see logs/more2_check.txt"; return 1; }; }
case $1 in follow) follow;; check) check;; *) echo "unknown step $1"; exit 1;; esac
