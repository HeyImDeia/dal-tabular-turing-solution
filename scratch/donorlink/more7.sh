#!/bin/bash
# NX22: MORE SIMULATED BATCHES for the 15 tables of the groups A and B (kind M, final_stage4.txt), then the long attribution nets of these tables once more on all batches (step long of more6.sh) and longer detector trees for T25 and T03 (step longf, on NX20's batches). Settings: nx22_settings.sh. Everything else comes from NX20 and NX21, which must be finished in the same folder; nothing of them is changed.
# usage: more7.sh sim     simulated rows, evidence, training data, source rows (more.sh), inputs (more2.sh), text columns as classes for T15 T32 T03 (more3.sh), all with STAGE=4 ; the same command goes on after an interruption ; logs/fq4.end ends it after the batches that are being worked on
#        more7.sh join    list of the batches (logs/all_<NEW>.list) and joined inputs (clsjoin.py: lkx -> lkw) of the finished new batches
#        more7.sh train   steps XSTEPS of nx22_settings.sh (more6.sh longf long)      more7.sh last    last step -> submissions/<NEW>.csv
# names of the files: more7.sh STEP [OLD NEW PREV], default NX20 NX22 NX21 (as arguments, not as environment: post16.py, igchain.py and ps3o.py read a variable OLD of their own)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 STAGE=4
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; L=$D/logs; K=scratch/links; PY=".venv/Scripts/python -W ignore"; O=${2:-NX20}; N=${3:-NX22}; PREV=${4:-NX21}; unset OLD; F=$D/final_stage4.txt; T15=T17,T31,T03,T25,T32,T13,T16,T26,T08,T28,T15,T30,T33,T38,T19
say() { echo "$(date '+%m-%d %H:%M:%S') more7: $*" >> $L/final.log; }
classes() { local q z; for q in $(tr -s ' \r' '\n\n' < $F); do z=${q%%:*}; until [ -e $L/$z.links.done ]; do [ -e $L/fq4.end ] && [ ! -e $L/$z.cache.done ] && return 0; [ -e $L/cls4.end ] && return 0; sleep 20; done; bash $D/more3.sh cls T15 T32 T03 || return 1; done; }
# extra real test rows of a batch, drawn with their probability of being real from the first stage (fixed seed per table and batch number), as s1fin2.sh does for the batches up to z259
extra() { local q n; for q in $(tr -s ' \r' '\n\n' < $F); do n=${q%%:*}; n=${n#z}; [ -e $D/augz$n.npz ] || $PY $D/augc3.py k1 $n >> $L/augc4.log 2>&1 || { say "ERROR augz$n"; return 1; }; done; }
sim() { extra || return 1; rm -f $L/cls4.end; [ -s $L/follow4.pid ] && kill -0 $(cat $L/follow4.pid) 2>/dev/null || { bash $D/more2.sh follow > $L/follow4.out 2>&1 & echo $! > $L/follow4.pid; }; classes > $L/cls4.out 2>&1 & c=$!
 bash $D/more.sh sim || { touch $L/cls4.end; say "ERROR sim"; return 1; }; for q in $(cat $L/fq4.have); do z=${q%%:*}; until [ -e $L/$z.links.done ] || grep -q "more2: ERROR inputs $z" $L/final.log; do sleep 10; done; done; wait $c; join; }
join() { bash $D/more3.sh cls T15 T32 T03 || return 1; : > $L/fq4.ok; for q in $(tr -s ' \r' '\n\n' < $F); do z=${q%%:*}; [ -e $L/$z.cache.done ] && [ -e $L/$z.links.done ] && [ -s $K/lkc/${z}_T15.npy ] && [ -s $K/lkc/${z}_T32.npy ] && [ -s $K/lkc/${z}_T03.npy ] && echo $q >> $L/fq4.ok; done
 { tr -s ' \r' '\n\n' < $L/all_$O.list | grep .; cat $L/fq4.ok; } > $L/all_$N.list.new; [ ! -s $L/all_$N.list ] || cmp -s $L/all_$N.list $L/all_$N.list.new || [ ! -e $L/final_${N}long.done ] || { say "ERROR all_$N.list has changed after the training"; return 1; }; mv $L/all_$N.list.new $L/all_$N.list
 NEED=T15,T32,T03 $PY $K/clsjoin.py $L/all_$N.list lkx lkw $T15 >> $L/join4.log 2>&1 && say "inputs joined: $(tr '\n' ' ' < $L/fq4.ok)" || { say "ERROR join, see logs/join4.log"; return 1; }; }
train() { [ -s $L/all_$N.list ] || { echo "first: more7.sh join"; return 1; }; . $D/nx22_settings.sh && bash $D/more6.sh $O $N $XSTEPS; }
fin() { . $D/nx22_settings.sh && bash $D/more6.sh $O $N last; }
case $1 in sim) sim;; join) join;; train) train;; last) fin;; *) echo "unknown step $1"; exit 1;; esac
