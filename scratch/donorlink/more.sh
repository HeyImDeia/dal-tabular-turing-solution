#!/bin/bash
# MORE SIMULATED BATCHES on top of a finished build of run_final.sh (same folder): the same programs and settings as the first 18 batches (G8 = three default runs of CTGAN, G8SLOW=999), only new batch numbers, that is new random numbers. Nothing of the finished build is changed.
# STAGE=4: a further round after the finished file that used stage 3 (final_stage4.txt, logs/fq4.*)
# usage: more.sh sim      simulated rows, evidence, training data and source rows of the batches in final_stage3.txt ; the same command goes on after an interruption ; logs/fq3.end ends it after the batches that are being worked on (then shorten final_stage3.txt to the finished ones, logs/fq3.have)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; L=$D/logs; G=${STAGE:-3}; F=$D/final_stage$G.txt
say() { echo "$(date '+%m-%d %H:%M:%S') more: $*" >> $L/final.log; }
sim() {
 cp $F $L/fq$G.list; for q in $(cat $L/fq$G.list); do grep -qx "$q" $L/fq2.list || echo $q >> $L/fq2.list; done
 rm -f $L/fq2.stop $L/fq$G.end $L/par_fq$G.list.done; export G8SLOW=999; say "start sim"
 for r in simc simg cpu gpu cache; do bash $D/fq2.sh $r > $L/fq${G}_$r.out 2>&1 & done; bash $D/parwatch.sh fq$G.list 2 > $L/parwatch$G.out 2>&1 & p=$!
 Z=$(tail -n 1 $L/fq$G.list); Z=${Z%%:*}; until { [ -e $L/$Z.cache.done ] && [ -e $L/par_fq$G.list.done ]; } || [ -e $L/fq$G.end ]; do sleep 20; done
 touch $L/fq2.stop; [ -e $L/fq$G.end ] && kill $p; wait
 : > $L/fq$G.have; for q in $(cat $L/fq$G.list); do z=${q%%:*}; [ -e $L/$z.cache.done ] && { bash $D/run_par.sh "${z#z}:${q##*:}" 2; echo $q >> $L/fq$G.have; }; done
 .venv/Scripts/python -W ignore scratch/links/simcheck.py $L/fq$G.have 4 > $L/simcheck$G.txt 2>&1 && say "end sim: $(tr '\n' ' ' < $L/fq$G.have)" || { say "ERROR sim, see logs/simcheck$G.txt"; return 1; }
}
case $1 in sim) sim;; *) echo "unknown step $1"; exit 1;; esac
