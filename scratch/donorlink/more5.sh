#!/bin/bash
# THE REST OF THE CHAIN WITHOUT ANYBODY WATCHING: waits until more.sh sim has finished all extra batches and more2.sh follow their inputs, then more3.sh cls (batches that came in since the last call) and more4.sh NAME all (training, last step). Every step can also be started by hand; what is done is not done again.
# usage: more5.sh NAME   (started any time after more.sh sim and more2.sh follow, in the same folder)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; D=scratch/donorlink; L=$D/logs; N=$1; F=$D/final_stage3.txt
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
say() { echo "$(date '+%m-%d %H:%M:%S') more5: $*" >> $L/final.log; }
[ -n "$N" ] && [ ! -e submissions/$N.csv ] || { echo "usage, or $N exists already"; exit 1; }
n0=$(wc -l < $L/final.log); say "$N waits for the batches"
left() { for q in $(tr -s ' \r' '\n\n' < $F | grep .); do [ -e $L/${q%%:*}.cache.done ] && [ -e $L/${q%%:*}.links.done ] || echo ${q%%:*}; done; grep -q " more: end sim" $L/final.log || echo simcheck; }
while [ -n "$(left)" ]; do
 tail -n +$((n0+1)) $L/final.log | grep -q " more: ERROR\| more2: ERROR" && { say "ERROR in the batches or their inputs, no training"; exit 1; }; sleep 20; done
say "batches and inputs complete"
bash $D/more3.sh cls || bash $D/more3.sh cls || { say "ERROR text columns"; exit 1; }
bash $D/more4.sh $N all && say "end $N: $(sha256sum submissions/$N.csv | cut -c1-16)" || { say "ERROR $N"; exit 1; }
