#!/bin/bash
# NX23: longer detector trees for seven tables (step longh of more6.sh) and another last step (settings: nx23_settings.sh). Everything else comes from NX20, NX21 and NX22, which must be finished in the same folder; nothing of them is changed.
# usage: more8.sh train   steps XSTEPS of nx23_settings.sh, if there are any      more8.sh last    last step -> submissions/<NEW>.csv
# names of the files: more8.sh STEP [OLD NEW], default NX20 NX23 (as arguments, not as environment: post16.py, igchain.py and ps3o.py read a variable OLD of their own)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
D=scratch/donorlink; O=${2:-NX20}; N=${3:-NX23}; unset OLD
case $1 in train) . $D/nx23_settings.sh; [ -z "$XSTEPS" ] && echo "nothing to train" || bash $D/more6.sh $O $N $XSTEPS;; last) . $D/nx23_settings.sh && bash $D/more6.sh $O $N last;; *) echo "unknown step $1"; exit 1;; esac
