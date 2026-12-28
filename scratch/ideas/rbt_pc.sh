#!/bin/bash
# PC version of rbt.sh: TWIN BATCH N = N1+300 of table T whose hidden samples are REAL rows of the table S from the same source (lists: siselig.py / sel17.py; simsis.py runs the unchanged simulators, mktw.py puts the generators that T does not hold in from the normal batch). Everything else is the normal pipeline; surroundings (contexts, halves) are those of the normal batch N1 (scratch/links/wjsite). Only new names are written: sim/z<N>, sim/halfz<N>, dens/*z<N>, xc/z<N>*, ct/c9z<N>, vs/par/z<N>_<T>.npz.
# usage, from the folder of the build: bash scratch/ideas/rbt_pc.sh "241 244" T17 T09 list|sim|cpu|gpu|cache|links|arith|all (all = sim cpu gpu cache; then links for T36 T23 T06 or arith for T17: their extra inputs in the folders lkx5 lkz5 lkw5 / lkx lkw that hold the normal batch) ; env ABS = generators absent from T (T17: 4, T36: 7,9), REAL=1 (the source rows also as scored rows, class 10, for the detector; default 0), W1 W2 W3 J (programs at a time), SEQ=1 (one program at a time on the graphics card), ALLOC (memory setting of torch, "" = none)
R0="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; M=$(cygpath -m "$R0" 2>/dev/null || echo "$R0"); cd "$R0"; T=$2; SI=$3; ABS=${ABS:-7,9}; D=scratch/donorlink; L=$D/logs; case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) V=Scripts; SEP=";";; *) V=bin; SEP=:;; esac
export PYTHONPATH=".$SEP$M/scratch/links/wjsite" PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VL=1 G5FILE=1 G9BIN=1 MCZ=3000 PYTORCH_CUDA_ALLOC_CONF=${ALLOC-per_process_memory_fraction:0.4,garbage_collection_threshold:0.5}; PY=".venv/$V/python -W ignore"; P="$PY $D"; [ "${REAL:-0}" = 1 ] && export SP10=1
$PY -c "import sys;m=sys.modules.get('sitecustomize');assert m and 'wjsite' in m.__file__" 2>/dev/null || { echo "ERROR scratch/links/wjsite is not active, the batch would get wrong surroundings"; exit 1; }
one() { N1=$1; N=$((N1+300)); Z=z$N; export REPOFF=$((4+4*N)) POOLSET=$Z HALFDIR=half$Z AUG=augz$N; O=$L/rt_$Z.$T; Q="-W ignore scratch/ideas/simsis.py $T $SI $N $D"; [ -e $D/augz$N.npz ] || cp $D/augz$N1.npz $D/augz$N.npz
case $2 in
 sim) [ -e $O.sim.done ] && return 0; ls $D/sim/$Z/g?/$T.parquet $D/sim/half$Z/${T}_?.parquet $D/xc/${Z}8a/${T}_0.npz >/dev/null 2>&1 && [ ! -e $O.sim.mine ] && { echo "ERROR $Z already holds other files of $T: take another batch number"; return 1; }; date > $O.sim.mine; export BGMW=3
  { .venv/$V/python $Q/half8.py half$Z 1350 4 $T > $O.sim.half.log 2>&1 &
    { OMP_NUM_THREADS=2 .venv/$V/python $Q/ganz.py $Z tvae 3 1.0 8$N 700 450 $T; OMP_NUM_THREADS=2 .venv/$V/python $Q/ganset.py "${Z}_def:;${Z}_dm1:mf=1,sd=1;${Z}_dm2:mf=1,sd=2" 1 $((800+10*N)) 700 $T; .venv/$V/python $Q/gan8m.py $Z 450 $T ${Z}_def,${Z}_dm1,${Z}_dm2; } > $O.sim.gan.log 2>&1 &
    ALLT=1 OMP_NUM_THREADS=2 .venv/$V/python $Q/ddpmz2.py $Z 1500 700 450 5$N $T > $O.sim.ddpm.log 2>&1 &
    case ",$ABS," in *,7,*) ;; *) .venv-gen/$V/python $Q/arfz.py $Z 2 1000 675 7$N 4 $T > $O.sim.arf.log 2>&1 & ;; esac
    case ",$ABS," in *,9,*) ;; *) .venv-llm/$V/python $Q/argnz.py $Z 2 1000 675 6$N 4 $T > $O.sim.argn.log 2>&1 & ;; esac
    wait; }
  REAL=${REAL:-0} $PY scratch/ideas/mktw.py $N1 $T $SI "$ABS" > $O.sim.mktw.log 2>&1 || { tail -n 3 $O.sim.mktw.log; echo "ERROR sim $Z $T"; return 1; }; tail -n 1 $O.sim.mktw.log | cut -c1-400
  for g in 3 6 7 8 9; do [ -s $D/sim/$Z/g$g/$T.parquet ] || { echo "ERROR sim $Z $T: generator $g missing"; tail -n 2 $O.sim.*.log; return 1; }; done; for r in 0 1 2 3; do [ -s $D/sim/half$Z/${T}_$r.parquet ] || { echo "ERROR sim $Z $T: rows of generators 1 2 4 5, part $r missing"; tail -n 2 $O.sim.half.log; return 1; }; done; date > $O.sim.done;;
 cpu) [ -e $O.cpu.done ] && return 0; { GR=rwsnb NT=80 MF=.8 W=${W1:-3} $P/pcda.py pr$Z 4 $T & W=${W2:-3} $P/dens2a.py d2$Z 0,1,2,3 $T 9 & CUDA_VISIBLE_DEVICES=-1 W=${W3:-2} .venv-llm/$V/python -W ignore $D/argn_dens.py ar1$Z 4 $T & wait; } >> $O.cpu.log 2>&1; date > $O.cpu.done;;
 gpu) [ -e $O.gpu.done ] && return 0; b() { if [ -n "$SEQ" ]; then "$@" >> $O.gpu.log 2>&1; else "$@" >> $O.gpu.log 2>&1 & fi; }; export OMP_NUM_THREADS=2
  SHARP=1,3,8 NIT=8 TABS=$T b $P/tvdens.py tv3$Z 0/1 8; b $P/dd6.py dd$Z $T; b $P/icda.py i$Z 4 $T 0/2; b $P/icda.py i$Z 4 $T 1/2; wait
  GS=0,1,4 b $P/icga.py ig14$Z 0,1,2,3 $T; GS=2,5 b $P/icga.py ig25$Z 0,1,2,3 $T; b $P/icgz.py igs$Z 0,1,2,3 $T 0/2; b $P/icgz.py igs$Z 0,1,2,3 $T 1/2; wait; date > $O.gpu.done;;
 cache) [ -e $O.cache.done ] && return 0; J=${J:-4}
  (EVX=3 DENS=d2$Z TV=tv3$Z AR=ar1$Z $P/evbuild.py ${Z}5x $T $J && SRCA=f:i$Z,p:pr$Z ICK=10,5,0 $P/evadda.py ${Z}5x ${Z}5 $T $J 0,1,2,3 && $P/addk.py ${Z}5 ${Z}6 dd$Z $J $T &&
  $P/igfeat.py igk$Z ig14$Z,ig25$Z,igs$Z $J $T && $P/kk.py igk$Z igkk$Z $J $T && $P/igsub.py igk$Z igks$Z && $P/addk.py ${Z}6 ${Z}8 igkk$Z $J $T && KOFF=$((1000+1000*N)) $P/algn.py b8 ${Z}8 ${Z}8a $J $T &&
  $P/addk.py ${Z}6 ${Z}7 igk$Z $J $T && KOFF=$((1000+1000*N)) $P/algn.py b7 ${Z}7 ${Z}7a $J $T &&
  DENS=d2$Z TV=tv3$Z AR=ar1$Z SNAP=1 $P/ctdat.py ${Z}7a c9$Z ig14$Z,ig25$Z,igs$Z i$Z pr$Z $J $T && $PY scratch/links/twpar.py $N $T && date > $O.cache.done) >> $O.cache.log 2>&1 || { echo "ERROR cache $Z $T"; tail -n 3 $O.cache.log; return 1; };;
 links) case $T in T36|T23|T06) ;; *) echo "links is for T36 T23 T06"; return 1;; esac; export LKTW=scratch/links/tw; [ -s $LKTW/t${N}_$T.npy ] || LKPF=${LKPF:-$D/post10_k2.npz} OMP_NUM_THREADS=2 ABS=$ABS $PY scratch/ideas/splt.py $T $SI $N > $O.links.log 2>&1 || { echo "ERROR splt $Z $T"; tail -n 3 $O.links.log; return 1; }; tail -n 1 $O.links.log | cut -c1-400
  for d in ${LKOUT:-lkx5 lkz5 lkw5}; do [ -s scratch/links/$d/z${N1}_$T.npy ] && [ ! -e scratch/links/$d/z${N}_$T.npy ] && { $PY scratch/ideas/lk36.py $N1 $T $d >> $O.links.log 2>&1 || { echo "ERROR lk36 $d"; tail -n 3 $O.links.log; return 1; }; tail -n 2 $O.links.log | head -n 1 | cut -c1-400; }; done; ls scratch/links/*/z${N}_$T.npy;;
 arith) [ $T = T17 ] || { echo "arith is only written for T17"; return 1; }; X=scratch/links/ax; S=scratch/links; for q in hid3:h3 pairg:pg trip:tr powin:pw fine2:f2; do $PY $S/${q%%:*}.py $X/${q##*:} $T $N ${J:-4} >> $O.arith.log 2>&1 || { echo "ERROR ${q%%:*}"; tail -n 4 $O.arith.log; return 1; }; done
  $PY $S/t17in.py $X/fo $N >> $O.arith.log 2>&1 || { echo "ERROR t17in"; tail -n 4 $O.arith.log; return 1; }; $PY scratch/ideas/axj17.py $N1 $T || { echo "ERROR axj17"; return 1; };;
esac; echo "$(date +%T) end $Z $T $2"; }
case $4 in
 list) case $T in T17) LKPF=$D/post10_k2.npz $PY scratch/ideas/sel17.py "$1";; *) $PY scratch/ideas/siselig.py $T $SI "$1";; esac;;
 all) for b in $1; do one $b sim || exit 1; done; for b in $1; do one $b cpu & one $b gpu & wait; one $b cache || exit 1; done; echo "RBTPC done $T $1";;
 *) for b in $1; do one $b $4 || exit 1; done;;
esac
