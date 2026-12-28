#!/bin/bash
# like sev.sh, network data with snapped values in ct/c9<Z>; only the table groups in env TGS ("T06,T13 T27,T31"). usage: TGS=.. sev2.sh z11 cpu|gpu|cache
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
Z=$1; N=${Z#z}; export REPOFF=$((4+4*N)) POOLSET=$Z HALFDIR=half$Z VL=1 G5FILE=1 G9BIN=1 AUG=augz$N; D=scratch/donorlink; L=$D/logs; P=".venv/Scripts/python -W ignore $D"
TG=($TGS)
have() { for t in ${1//,/ }; do for g in 3 6 7 8 9; do until [ -e $D/sim/$Z/g$g/$t.parquet ]; do sleep 5; done; done; done; sleep 5; }
wfor() { until [ -e $1 ]; do sleep 3; done; }
for i in $(seq 0 $((${#TG[@]}-1))); do T=${TG[$i]}
case $2 in
 cpu) have $T; [ -e $L/$Z.cpu$i.done ] && continue
  GR=rwsnb NT=80 MF=.8 W=${W1:-3} $P/pcda.py pr$Z 4 $T >> $L/${Z}e_pr.log 2>&1 & W=${W2:-3} $P/dens2a.py d2$Z 0,1,2,3 $T 9 >> $L/${Z}e_d2.log 2>&1 &
  CUDA_VISIBLE_DEVICES=-1 W=${W3:-2} .venv-llm/Scripts/python -W ignore $D/argn_dens.py ar1$Z 4 $T >> $L/${Z}e_ar.log 2>&1 & wait; date > $L/$Z.cpu$i.done;;
 gpu) have $T; [ -e $L/$Z.gpu$i.done ] && continue
  (SHARP=1,3,8 NIT=8 TABS=$T $P/tvdens.py tv3$Z 0/1 8 >> $L/${Z}e_tv.log 2>&1; $P/dd6.py dd$Z $T >> $L/${Z}e_dd.log 2>&1) &
  for s in 0 1; do OMP_NUM_THREADS=2 $P/icda.py i$Z 4 $T $s/2 >> $L/${Z}e_ic$s.log 2>&1 & done; wait
  GS=0,1,4 $P/icga.py ig14$Z 0,1,2,3 $T >> $L/${Z}e_ig14.log 2>&1 & GS=2,5 $P/icga.py ig25$Z 0,1,2,3 $T >> $L/${Z}e_ig25.log 2>&1 &
  for t in ${T//,/ }; do rm -f $D/dens/igs$Z/${t}_[0-3].claim; done   # marks of an interrupted run (only one card role works on a batch)
  for s in 0 1; do $P/icgz.py igs$Z 0,1,2,3 $T $s/2 >> $L/${Z}e_igs$s.log 2>&1 & done; wait; date > $L/$Z.gpu$i.done;;
 cache) wfor $L/$Z.cpu$i.done; wfor $L/$Z.gpu$i.done; [ -e $L/$Z.cache$i.done ] && continue; J=${J:-6}; O=$L/${Z}e_cache.log
  (EVX=3 DENS=d2$Z TV=tv3$Z AR=ar1$Z $P/evbuild.py ${Z}5x $T $J && SRCA=f:i$Z,p:pr$Z ICK=10,5,0 $P/evadda.py ${Z}5x ${Z}5 $T $J 0,1,2,3 && $P/addk.py ${Z}5 ${Z}6 dd$Z $J $T &&
  $P/igfeat.py igk$Z ig14$Z,ig25$Z,igs$Z $J $T && $P/kk.py igk$Z igkk$Z $J $T && $P/igsub.py igk$Z igks$Z && $P/addk.py ${Z}6 ${Z}8 igkk$Z $J $T && KOFF=$((1000+1000*N)) $P/algn.py b8 ${Z}8 ${Z}8a $J $T &&
  $P/addk.py ${Z}6 ${Z}7 igk$Z $J $T && KOFF=$((1000+1000*N)) $P/algn.py b7 ${Z}7 ${Z}7a $J $T && KOFF=$((1000+1000*N)) $P/algn.py b6 ${Z}6 ${Z}6a $J $T && $P/colsame.py x4s ${Z}6a ${Z}6s $J $T && $P/addk.py ${Z}6s ${Z}6t dd$Z $J $T && $P/addk.py ${Z}6t ${Z}7t igks$Z $J $T &&
  DENS=d2$Z TV=tv3$Z AR=ar1$Z SNAP=1 $P/ctdat.py ${Z}7a c9$Z ig14$Z,ig25$Z,igs$Z i$Z pr$Z $J $T && CTP=c9 $P/slim.py $Z $T && date > $L/$Z.cache$i.done || echo "ERROR cache group $i") >> $O 2>&1;;
esac; done
date > $L/$Z.$2.done
