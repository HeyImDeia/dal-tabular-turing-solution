#!/bin/bash
# source rows (parents.py) of the simulated rows of every batch in LIST as soon as the batch is cached; ends after the last one. usage: parwatch.sh LIST (in logs/) [jobs]
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; L=scratch/donorlink/logs
for q in $(cat $L/$1); do n=${q%%:*}; n=${n#z}; until [ -e $L/z$n.cache.done ]; do sleep 20; done; bash scratch/donorlink/run_par.sh "$n:${q##*:}" ${2:-2}; done; date > $L/par_$1.done
