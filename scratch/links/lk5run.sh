#!/bin/bash
# Steps for the joint models of the three linked tables (T36, T23, T06): positions of the source rows of all simulated copies (parid.py) and the exact copy rules with the sister records as possible hidden parents (lk5.py), for every batch of a list that holds these tables. Files that exist are kept.
# LKPF must name the file with the row posterior (weights of the sister test rows).
# usage: LKPF=FILE.npz lk5run.sh LISTFILE|"z232:B z233:C .." LKDIR LK5DIR [JOBS] [THREADS per job]
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; [ -e "$LKPF" ] || { echo "ERROR LKPF: file with the row posterior missing"; exit 1; }; export LKPF PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LKDIR=$2 LK5DIR=$3; J=${4:-3}; export NUMBA_NUM_THREADS=${5:-5}; P=".venv/Scripts/python -W ignore scratch/links"; mkdir -p $3
[ -e "$1" ] && L=$(cat "$1") || L=$1; b=""; for q in $L; do n=${q%%:*}; case ${q##*:} in A|B|C) b="$b ${n#z}";; esac; done
m=""; for n in $b; do for T in T36 T23 T06; do [ -e scratch/links/parid/z${n}_$T.npz ] || { m="$m $n"; break; }; done; done; [ -n "$m" ] && bash scratch/links/run_parid.sh "$m" $J
for n in $b; do for T in T36 T23 T06; do [ -e $3/z${n}_$T.npy ] && continue; while [ $(jobs -r | wc -l) -ge $J ]; do sleep 1; done; $P/lk5.py $T $n & done; done; wait
e=0; for n in $b; do for T in T36 T23 T06; do [ -e $3/z${n}_$T.npy ] && [ -e scratch/links/parid/z${n}_$T.npz ] || { echo "ERROR missing z${n}_$T"; e=1; }; done; done; exit $e
