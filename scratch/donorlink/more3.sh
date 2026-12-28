#!/bin/bash
# THE NEXT IMPROVED FILE on top of a finished build of improve.sh in the same folder (nothing of it is changed or overwritten): more simulated batches (more.sh, more2.sh) and text columns with many values as classes instead of numbers (icp4.py).
# usage: more3.sh cls [T ..]      densities of the many-level category columns as classes for the tables where the raw test showed a gain (T15 T32 T03 with their own rows; T23 T06 also with the rows of the linked tables), all batches whose evidence is finished ; the same command goes on later with the batches that came in between
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; L=$D/logs; K=scratch/links; PY=".venv/Scripts/python -W ignore"
say() { echo "$(date '+%m-%d %H:%M:%S') more3: $*" >> $L/final.log; }
all() { cat $D/final_stage2.txt $D/final_stage3.txt $([ "${STAGE:-3}" = 4 ] && echo $D/final_stage4.txt) | tr -s ' \r' '\n\n' | grep .; }
# finished batches that hold table $2 (letters $1 of the batch list) and have no class inputs of it yet; K tables ($3) need the densities with the sister context
ready() { for q in $(all); do z=${q%%:*}; case $1 in *${q##*:}*) [ -e $L/$z.cache.done ] || continue; [ -n "$3" ] && [ ! -s $K/lkqx/${z}_$2.npy ] && continue; [ -s $K/lkc/${z}_$2.npy ] && continue; echo ${z#z};; esac; done | paste -sd,; }
cls() { e=0; while [ -s $L/cls.pid ] && kill -0 $(cat $L/cls.pid) 2>/dev/null; do sleep 10; done; echo $$ > $L/cls.pid   # never twice at the same time
 for T in ${*:-T15 T32 T23 T06 T03}; do case $T in T23|T06) b=$(ready ABC $T K); s="sis own"; i=1;; T32|T03) b=$(ready ABM $T); s=own; i=0;; T15) b=$(ready AM $T); s=own; i=0;; *) echo "no group for $T"; return 1;; esac
  [ -n "$b" ] || { say "cls $T: nothing new"; continue; }; say "start cls $T $b"; if bash $K/hiq.sh $T $b "$s" C && SIS=$i $PY $K/lkc.py $T $b >> $K/logs/lkc.log 2>&1; then say "end cls $T"; else say "ERROR cls $T"; e=1; fi; done; rm -f $L/cls.pid; return $e; }
case $1 in cls) shift; cls $*;; *) echo "unknown step $1"; exit 1;; esac
