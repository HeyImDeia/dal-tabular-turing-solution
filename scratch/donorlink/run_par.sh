#!/bin/bash
# parents (parents.py) of the simulated rows of all finished batches of the second stage: "N:GROUP ..." ; files that exist are skipped
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; W=scratch/donorlink
C=T36,T23,T06,T14,T27; B=$C,T17,T31,T03,T25,T32; A=$B,T13,T16,T26,T08,T28,T15,T30,T33,T38,T19; M=T17,T31,T03,T25,T32,T13,T16,T26,T08,T28,T15,T30,T33,T38,T19; V=T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34
for q in $1; do n=${q%%:*}; g=${q##*:}; t=""; for x in $(echo ${!g} | tr , ' '); do [ -e $W/vs/par/z${n}_$x.npz ] || t=$t,$x; done; [ -z "$t" ] && continue
 REPOFF=$((4+4*n)) HALFDIR=halfz$n AUG=augz$n POOLSET=z$n VL=1 G5FILE=1 G9BIN=1 MCZ=3000 nice -n 5 .venv/Scripts/python -W ignore $W/parents.py $n ${t#,} ${2:-3} >> $W/logs/par.log 2>&1 || echo "z$n FAILED" >> $W/logs/par.log; done; echo "$(date) all done $1" >> $W/logs/par.log
