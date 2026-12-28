#!/bin/bash
# simulated rows of one second-stage batch: sgen3.sh with three times as many scored rows per simulated copy (900 -> 2700 rows per class and split). At this size of the training set the number of rows counts, not the number of copies (slopec.py: T36 .8393 against .8402, T23 .8686 against .8687 for the same number of rows from one or two batches).
# G8 comes from three training settings (one copy per world and setting; the third with rare levels merged before training) for the tables that can have G8 rows. TB = tables in processing order. usage: TB=T06,T13 sgen4.sh z230 half|gan|ddpm|arf|argn
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; Z=$1; N=${Z#z}; export REPOFF=$((4+4*N)) AUG=augz$N G9BIN=1; L=scratch/donorlink/logs; S=scratch/donorlink/sim; P=".venv/Scripts/python -W ignore scratch/donorlink"
[ -e $L/${Z}_$2.done ] && exit 0
case $2 in
 half) OMP_NUM_THREADS=1 $P/half8.py half$Z 1350 ${W:-3} $TB > $L/${Z}_half.log 2>&1;;
 gan) rm -f $S/$Z/g3/*.claim $S/$Z/g8/*.claim   # marks of an interrupted run: without this line its table would be skipped for ever (one program per batch and step)
  export BGMW=${W:-3}; A=""; B=""; for t in ${TB//,/ }; do case $t in T13|T16|T20|T28|T33|T38) B=$B,$t;; *) A=$A,$t;; esac; done; A=${A#,}; B=${B#,}
  $P/ganz.py $Z tvae 3 1.0 8$N 700 450 $TB > $L/${Z}_gan.log 2>&1
  [ -n "$B" ] && $P/ganz.py $Z ctgan 3 1.0 8$N 700 450 $B > $L/${Z}_gan8d.log 2>&1
  # G8 = default settings of the ctgan package (runfit2.py: correlations and category shares of the real G8 rows fit the default, ratio 1.03 and .91, not the better trained settings, 1.45 and 1.87). Up to z231 two of the three copies per world came from better trained settings; from z232 on three independent default runs, two of them with rare levels merged before training (catdev.py)
  # from z250 on (G8SLOW = first batch) the runs learn more slowly (learning rate 1e-4 twice, 5e-5 once instead of 2e-4): the numeric columns of default runs drift 2 to 5 times as much as those of the real G8 rows, the correlations stay the same (scratch/links/g8cmp.py, g8raw.py)
  if [ $N -ge ${G8SLOW:-250} ]; then GS="${Z}_def:lr=1e-4;${Z}_dm1:lr=1e-4,mf=1,sd=1;${Z}_dm2:lr=5e-5,mf=1,sd=2"; GD="def dm1 dm2"; elif [ $N -ge 232 ]; then GS="${Z}_def:;${Z}_dm1:mf=1,sd=1;${Z}_dm2:mf=1,sd=2"; GD="def dm1 dm2"; else GS="${Z}_def:;${Z}_m200:lr=5e-4,b=200,cap=6000;${Z}_m100:lr=5e-4,b=100,cap=6000,mf=1"; GD="def m200 m100"; fi
  if [ -n "$A" ]; then $P/ganset.py "$GS" 1 $((800+10*N)) 700 $A > $L/${Z}_g8_0.log 2>&1 &
   for T in ${A//,/ }; do for d in $GD; do until [ -e $S/gset/${Z}_$d/$T.parquet ] || grep -q "Error" $L/${Z}_g8_0.log; do sleep 2; done; done; sleep 1; $P/gan8m.py $Z 450 $T $(for d in $GD; do printf "%s," ${Z}_$d; done | sed 's/,$//') >> $L/${Z}_g8.log 2>&1 || echo "ERROR $T" >> $L/${Z}_g8.log; done; wait
   rm -f $S/gset/bgm_*_8_$((800+10*N))_*.pkl; fi;;
 ddpm) rm -f $S/$Z/g6/*.claim2; ALLT=1 $P/ddpmz2.py $Z ${NG:-1500} 700 450 5$N $TB > $L/${Z}_ddpm.log 2>&1;;
 arf) OMP_NUM_THREADS=1 .venv-gen/Scripts/python -W ignore scratch/donorlink/arfz.py $Z 2 1000 675 7$N ${W:-4} $TB > $L/${Z}_arf.log 2>&1;;
 argn) OMP_NUM_THREADS=1 .venv-llm/Scripts/python -W ignore scratch/donorlink/argnz.py $Z 2 1000 675 6$N ${W:-5} $TB > $L/${Z}_argn.log 2>&1;;
esac
date > $L/${Z}_$2.done
