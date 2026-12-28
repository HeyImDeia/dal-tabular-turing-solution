#!/bin/bash
# generator mix and row posterior k2 from the second-stage batches z232 to z243: moments of simulated against test rows (zc5.py, trees of one group of batches score the other group), then post14.py. No older model enters.
# Last step: the number of real test rows is known exactly for most tables (latn2.py: size of the set the columns were standardised on; exact.py), post15.py repeats the composition with these numbers.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 C2=k2 NJ=${NJ:-4}; D=scratch/donorlink; P=".venv/Scripts/python -W ignore $D"; K=".venv/Scripts/python -W ignore scratch/links"
$P/zc5.py "232+236+240@0123,233+238+242@0123" T36,T23,T06,T14,T27 800 2 2 k2t &&
$P/zc5.py "232+237@0123,235+239@0123" T17,T31,T03,T25,T32 800 2 2 k2t &&
$P/zc5.py "235@0123,239@0123" T13,T16,T26,T08,T28,T15,T30,T33,T38,T19 800 2 2 k2t &&
$P/zc5.py "234@0123,243@0123" T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34 800 2 2 k2t &&
$P/post14.py k2t k2a k2 &&
$K/latn2.py $D/post10_k2a.npz all && $K/exact.py scratch/links/ntrue.npz $D/post10_k2a.npz scratch/links/exact.npz &&
EXACT=scratch/links/exact.npz $K/post15.py k2t k2 k2
