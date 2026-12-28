#!/bin/bash
# THE WHOLE FINAL PIPELINE in one command, from the raw data to the submission file. Every step leaves a done file in logs/, so after an interruption the same command goes on where it stopped (run it only once at a time: leftover claims of killed evidence steps are deleted at the start).
# usage: bash scratch/donorlink/run_final.sh NAME     -> submissions/NAME.csv ; progress in scratch/donorlink/logs/final.log
# needs data/raw, scratch/challenge/tabicl-{classifier,regressor}-v2-20260212.ckpt, scratch/challenge/icldeps, the environments .venv .venv-gen .venv-llm (REPRODUCE.md)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; L=$D/logs; P=".venv/Scripts/python -W ignore $D"; NAME=$1; [ -n "$NAME" ] || exit 1; mkdir -p $L scratch/g6hunt/pred
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $L/final.log; }
step() { n=$1; shift; [ -e $L/final_$n.done ] && return; say "start $n"; if "$@" >> $L/final_$n.log 2>&1; then date > $L/final_$n.done; say "end $n"; else say "ERROR $n"; exit 1; fi; }
roles() { rm -f $L/$1.stop; for r in simc simg cpu gpu cache; do bash $D/$1.sh $r > $L/$1_$r.out 2>&1 & done; }
last() { local e=($(cat $L/$1.list)); echo ${e[-1]%%:*}; }
find $D/dens -name '*.claim' -delete 2>/dev/null
# files the steps need: constants of the package, public checkpoints, competition data (without one of them the roles would wait for ever)
for f in $D/const.npz $D/cutA.npz $D/cutB.npz scratch/links/lines.json $D/final_stage1.txt $D/final_stage2.txt scratch/challenge/tabicl-{classifier,regressor}-v2-20260212.ckpt scratch/challenge/icldeps/tabicl data/raw .venv/Scripts .venv-gen/Scripts .venv-llm/Scripts; do [ -e $f ] || { say "ERROR missing: $f"; echo "missing: $f (see README, setup_env.sh)"; exit 1; }; done
# says so at once when a step of a batch fails (the other roles go on waiting for its files); a process of its own, so that no wait of this script counts it
( { while kill -0 $$ 2>/dev/null; do E=$(grep -lE '^ERROR|^Traceback' $L/z*.log 2>/dev/null | tr '\n' ' '); [ -n "$E" ] && { say "ERROR in $E: stop this program, repair the cause, delete these logs and the done files of the step (logs/z<batch>_<step>.done, logs/z<batch>.<role>.done), start the same command again"; break; }; sleep 60; done; } > /dev/null 2>&1 & )
step const $P/mkconst.py unpack
step noaug $P/noaug.py 150,152,154
# limits of the hidden samples for generator 6, from the competition's own rows (the package holds the same file already)
[ -e scratch/g6_bounds.npz ] || step bounds .venv/Scripts/python -W ignore scratch/links/bounds6.py
[ -e $L/fq.list ] || cp $D/final_stage1.txt $L/fq.list; [ -e $L/fq2.list ] || cp $D/final_stage2.txt $L/fq2.list
# first stage: three batches without any test rows -> generator mix k1, sample sizes, extra real rows
if [ ! -e $L/s1.done ]; then say "start stage 1"; roles fq; bash $D/s1fin2.sh; touch $L/fq.stop; wait; [ -e $L/s1.done ] || { say "ERROR stage 1"; exit 1; }; say "end stage 1"; fi
# second stage: all batches of final_stage2.txt
Z=$(last fq2); if [ ! -e $L/par_fq2.list.done ]; then say "start stage 2"; roles fq2; bash $D/parwatch.sh fq2.list 2 > $L/parwatch.out 2>&1 & until [ -e $L/$Z.cache.done ] && [ -e $L/par_fq2.list.done ]; do sleep 20; done; touch $L/fq2.stop; wait; say "end stage 2"; fi
if grep -lE '^ERROR|^Traceback' $L/z*.log > $L/final_errors.txt 2>/dev/null; then say "ERROR in $(tr '\n' ' ' < $L/final_errors.txt)"; exit 1; fi
# every simulated batch must be complete (the simulation drivers go on after a failed table)
step simcheck .venv/Scripts/python -W ignore scratch/links/simcheck.py $L/fq2.list 4
step k2 bash $D/k2.sh
# comparison with the rows of the competition's other tables that share records, exact arithmetic of the raw numbers; weights of the test rows from k2
step links bash $D/train_final.sh links
# training reals and unseen reals must have the same inputs
step check bash $D/train_final.sh check
step lists bash $D/train_final.sh lists
# training: XGBoost trees and nets side by side on the graphics card; copy tilt and the last estimate of the composition (k3) on the processor
( step trees bash $D/train_final.sh trees ) & ( step nets bash $D/train_final.sh nets ) & ( step k3 bash $D/train_final.sh k3; step tilt bash $D/train_final.sh tilt ) & wait; for s in trees nets k3 tilt; do [ -e $L/final_$s.done ] || exit 1; done
step fuse bash $D/train_final.sh fuse $NAME
say "done: submissions/$NAME.csv"
