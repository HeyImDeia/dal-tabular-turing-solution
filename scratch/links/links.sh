#!/bin/bash
# Record links between the competition's own tables: raw values of all cached rows (lkraw.py), then their comparison with the rows of the sister tables (lk.py: T36 T23 T06, lk2.py: T03 T13 T16). Sister test rows count with their probability of being real, taken from POSTERIOR (a file with PO). Files that exist are kept.
# usage: links.sh LISTFILE|"z232:B z233:C .." POSTERIOR.npz OUTDIR [JOBS]     (OUTDIR = LKDIR of gbt10.py and mlpm.py)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; P=".venv/Scripts/python -W ignore scratch/links"; J=${4:-3}; mkdir -p scratch/links/raw scratch/links/lk $3
[ -e "$1" ] && L=$(cat "$1") || L=$1; c=""; b=""; a=""
for q in $L; do n=${q%%:*}; n=${n#z}; case ${q##*:} in A) a=$a,$n; b=$b,$n; c=$c,$n;; B) b=$b,$n; c=$c,$n;; C) c=$c,$n;; M) a=$a,$n; b=$b,$n;; esac; done; a=${a#,}; b=${b#,}; c=${c#,}
e=0; for q in $L; do n=${q%%:*}; n=${n#z}; case ${q##*:} in A) t=T36,T23,T06,T03,T13,T16;; B) t=T36,T23,T06,T03;; C) t=T36,T23,T06;; M) t=T03,T13,T16;; *) continue;; esac
 while [ $(jobs -r | wc -l) -ge $J ]; do sleep 1; done; $P/lkraw.py $n $t & done; wait
export LKPF=$2 LKDIR=$3
for x in "lk.py T36 $c" "lk.py T23 $c" "lk.py T06 $c" "lk2.py T03 $b" "lk2.py T13 $a" "lk2.py T16 $a"; do set -- $x; [ -n "$3" ] && { $P/$1 $2 $3 || e=1; }; done
# every batch must be there for every table before the trainers may use the comparisons
for x in "T36 $c" "T23 $c" "T06 $c" "T03 $b" "T13 $a" "T16 $a"; do set -- $x; for n in ${2//,/ }; do [ -e $LKDIR/z${n}_$1.npy ] || { echo "ERROR missing z${n}_$1"; e=1; }; done; [ $e = 0 ] && touch scratch/links/lk/$1.on; done
exit $e
