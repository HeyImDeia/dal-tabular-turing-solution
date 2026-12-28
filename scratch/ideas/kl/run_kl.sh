#!/bin/bash
# KUMO PARTS ON TOP OF A FINISHED FILE (one command, RTX 5080, resumable: finished tables and rounds are kept).
# usage, from the folder of the build: bash scratch/ideas/kl/run_kl.sh NX20 [run|judge|det|file NEW]
#   run   = ATTRIBUTION: package and weights (scratch/kumo/get.sh, checksums), then the context models -> scratch/donorlink/kl/KL<NAME>/<T>.npz : T23 and T06 with twin contexts, nine other hard tables with normal contexts (T36 stays out)
#   judge = kllab.py on the real labelled rows at the weights .1 .2 .3 (attribution, needs no graphics card)
#   det   = DETECTOR: ten-class context models (kldet.py) for the tables DT -> scratch/donorlink/kl/KD<NAME>/<T>.npz, then the complete part scratch/g6hunt/pred/KD<NAME> (klfill.py; tables without context models get the blend of the detector parts of NAME, which leaves them as they are)
#   file  = the new file NEW (final2.sh, no training) from what is there: attribution = .8 x the blend of NAME + .2 x Kumo (WK=.5 next to 1 + .5 + .5) if "run" is complete, detector = the parts of NAME + KD<NAME> with weight DW next to 1 + 1 if "det" is complete ; KLOFF=1 / KDOFF=1 leaves one of them out
# env BASE (NX18 = build whose presence file post10_<BASE>c is used), LKDIR (inputs of the batches as in the training of NAME), PARTS, DPARTS, SPEC, TB (batches and tables with normal contexts), TWS, TWT (batches and tables with twin contexts, TWT="" = none), ROUNDS (4), VIEWS (12) ; detector: DT DS (tables and batches), DW, DNC DCX DRD DV DNF DSZ DFO (DRD was called DR until December 27, a name that nx21_settings.sh uses for something else ; rows per generator, contexts per round and fold, rounds, views, inputs, model size, folds), PFD (k2 = posterior file of the final detectors)
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; N=$1; W=${2:-run}; B=${BASE:-NX18}; TAG=KL$N; KD=KD$N; D=scratch/donorlink; V=".venv/Scripts/python -W ignore"; [ -x .venv/Scripts/python ] || [ -x .venv/Scripts/python.exe ] || V=".venv/bin/python -W ignore"; P="$V scratch/ideas/kl"
export FIN=$N PFU=${B}c LKDIR=${LKDIR:-scratch/links/lkw} SIZE=medium ROUNDS=${ROUNDS:-4} VIEWS=${VIEWS:-12} SEED=0; A=${PARTS:-TXX$N*1+NSX${N}1*.5+NSX${N}2*.5}; E=${DPARTS:-DXX$N*1+NDX$N*1}
S=${SPEC:-z250;z252;z254;z256;z258;z255;z259;z235;z239;z244;z247;z248;z241;z246;z237;z232}; T=${TB:-T27,T17,T14,T30,T25,T32,T15,T31,T38}; TS=${TWS:-z532;z535;z538}; TT=${TWT-T23,T06}; ALL=$TT${TT:+,}$T; DT=${DT:-T36,T23,T06,T14,T30,T38}; DS=${DS:-z250;z252;z254;z256;z258;z255;z259;z235;z239;z244;z247;z248;z241;z246;z237;z232}
have() { local n=0 t; for t in ${2//,/ }; do [ -s $D/kl/$1/$t.npz ] && n=$((n+1)) || [ -n "$3" ] || echo "ERROR table $t of $1 missing"; done; [ $n = $(echo ${2//,/ } | wc -w) ]; }
[ -s $D/final_$N.npz ] && [ -s $D/post10_${B}c.npz ] || { echo "ERROR final_$N.npz or post10_${B}c.npz missing"; exit 1; }
case $W in
 run) bash scratch/kumo/get.sh || { echo "ERROR package or weights"; exit 1; }
  if [ -n "$TT" ]; then $V scratch/links/twpar.py $(echo "$TS" | tr -d 'z ' | tr ';' ',') $TT && $P/klatt.py $TAG "$TS" $TT || { echo "ERROR klatt, twin contexts"; exit 1; }; fi
  $P/klatt.py $TAG "$S" $T || { echo "ERROR klatt"; exit 1; }
  have $TAG $ALL || exit 1; echo "all tables finished"; $P/kllab.py $TAG "$A" .1,.2,.3;;
 judge) $P/kllab.py $TAG "$A" .1,.2,.3;;
 det) bash scratch/kumo/get.sh || { echo "ERROR package or weights"; exit 1; }
  PFU=${PFD:-k2} NC=${DNC:-1000} CTXS=${DCX:-8} ROUNDS=${DRD:-2} VIEWS=${DV:-16} NF=${DNF:-100} SIZE=${DSZ:-medium} FO=${DFO:-4} $P/kldet.py $KD "$DS" $DT || { echo "ERROR kldet"; exit 1; }
  have $KD $DT || exit 1; $P/klfill.py $KD $KD "$E" || { echo "ERROR klfill"; exit 1; }; echo "detector part ready: scratch/g6hunt/pred/$KD, weight DW=${DW:-.9} next to $E";;
 file) [ -n "$3" ] || { echo "ERROR name of the new file missing"; exit 1; }; k=; if [ -z "$KLOFF" ]; then have $TAG $ALL || { echo "first: run (or KLOFF=1)"; exit 1; }; k=$TAG; fi
  if [ -z "$KDOFF" ]; then have $KD $DT && [ $(ls scratch/g6hunt/pred/$KD/*.npz 2>/dev/null | wc -l) = 38 ] || { echo "first: det (or KDOFF=1)"; exit 1; }; E="$E+$KD*${DW:-.9}"; fi
  echo "attribution $A ${k:++ Kumo .2}, detector $E"; TW=- KL=$k WK=.5 AP="$A" DP="$E" bash $D/final2.sh $3 $B;;
 *) echo "usage: run_kl.sh NAME [run|judge|det|file NEW]"; exit 1;;
esac
