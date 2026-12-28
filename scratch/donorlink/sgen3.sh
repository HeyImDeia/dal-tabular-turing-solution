#!/bin/bash
# simulated rows of one disjoint-worlds batch (from z14 on): like sgen.sh, KAG = copies of ARF and TabularARGN per world (NRA rows each, NPA scored); G8 comes from three training settings (one process, one copy per world and setting) for the tables that can have G8 rows; TB = tables in processing order. usage: TB=T06,T13 sgen2.sh z14 half|gan|ddpm|arf|argn
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; Z=$1; N=${Z#z}; export REPOFF=$((4+4*N)) AUG=augz$N G9BIN=1; L=scratch/donorlink/logs; S=scratch/donorlink/sim; P=".venv/Scripts/python -W ignore scratch/donorlink"
[ -e $L/${Z}_$2.done ] && exit 0
case $2 in
 half) OMP_NUM_THREADS=1 $P/half8.py half$Z 450 ${W:-3} $TB > $L/${Z}_half.log 2>&1;;
 gan) rm -f $S/$Z/g3/*.claim $S/$Z/g8/*.claim   # marks of an interrupted run: without this line its table would be skipped for ever (one program per batch and step)
  export BGMW=${W:-3}; M=""; [ "$N" -ge 230 ] && M=",mf=1"; A=""; B=""; for t in ${TB//,/ }; do case $t in T13|T16|T20|T28|T33|T38) B=$B,$t;; *) A=$A,$t;; esac; done; A=${A#,}; B=${B#,}
  $P/ganz.py $Z tvae 3 1.0 8$N 700 150 $TB > $L/${Z}_gan.log 2>&1
  [ -n "$B" ] && $P/ganz.py $Z ctgan 3 1.0 8$N 700 150 $B > $L/${Z}_gan8d.log 2>&1
  if [ -n "$A" ]; then $P/ganset.py "${Z}_def:;${Z}_m200:lr=5e-4,b=200,cap=6000;${Z}_m100:lr=5e-4,b=100,cap=6000$M" 1 $((800+10*N)) 700 $A > $L/${Z}_g8_0.log 2>&1 &
   for T in ${A//,/ }; do for d in def m200 m100; do until [ -e $S/gset/${Z}_$d/$T.parquet ] || grep -q "Error" $L/${Z}_g8_0.log; do sleep 2; done; done; sleep 1; $P/gan8m.py $Z 150 $T ${Z}_def,${Z}_m200,${Z}_m100 >> $L/${Z}_g8.log 2>&1 || echo "ERROR $T" >> $L/${Z}_g8.log; done; wait
   rm -f $S/gset/bgm_*_8_$((800+10*N))_*.pkl; fi;;
 ddpm) rm -f $S/$Z/g6/*.claim2; ALLT=1 $P/ddpmz2.py $Z ${NG:-1500} 700 150 5$N $TB > $L/${Z}_ddpm.log 2>&1;;
 arf) OMP_NUM_THREADS=1 .venv-gen/Scripts/python -W ignore scratch/donorlink/arfz.py $Z ${KAG:-2} ${NRA:-1000} ${NPA:-225} 7$N ${W:-4} $TB > $L/${Z}_arf.log 2>&1;;
 argn) OMP_NUM_THREADS=1 .venv-llm/Scripts/python -W ignore scratch/donorlink/argnz.py $Z ${KAG:-2} ${NRA:-1000} ${NPA:-225} 6$N ${W:-5} $TB > $L/${Z}_argn.log 2>&1;;
esac
date > $L/${Z}_$2.done
