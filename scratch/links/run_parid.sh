#!/bin/bash
# row positions of the parents of all simulated copies for the sister tables; run_parid.sh "230 231 .." [jobs]
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in $1; do REPOFF=$((4+4*n)) HALFDIR=halfz$n AUG=augz$n POOLSET=z$n VL=1 G5FILE=1 G9BIN=1 MCZ=3000 .venv/Scripts/python -W ignore scratch/links/parid.py $n T36,T23,T06 ${2:-3}; done
