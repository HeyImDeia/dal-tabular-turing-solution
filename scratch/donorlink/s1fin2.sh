#!/bin/bash
# end of the first stage of the final pipeline: trees on batches z150 (12 small tables), z152 (9 medium), z154 (17 large) without any test rows -> composition and row posterior k1 -> size of the hidden training sample per table (hs_k1.npz, used by smv.hs from batch z230 on) -> extra real test rows for the second-stage batches, drawn with their probability of being real (augz230 to augz259). Table groups are processed as soon as their batch is ready.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 C2=s1; D=scratch/donorlink; L=$D/logs; P=".venv/Scripts/python -W ignore $D"
s=T06,T17,T27,T31,T25,T03,T13,T23,T14,T16,T26,T36; m=T08,T15,T28,T30,T32,T20,T33,T37,T38; r=T02,T04,T07,T10,T21,T35,T01,T05,T11,T12,T18,T19,T09,T22,T24,T29,T34
{ for x in 150:$s 152:$m 154:$r; do N=${x%%:*}; until [ -e $L/z$N.cache.done ]; do sleep 5; done; $P/zc5.py "$N@01,$N@23" ${x##*:} 800 3 2 s1t || exit 1; done
$P/post14.py s1t k1 s1 && $P/mkhs.py k1 $D/hs_k1.npz && $P/augc3.py k1 $(seq -s, 230 259) && date > $L/s1.done || echo "ERROR first stage"; } > $L/s1.log 2>&1
