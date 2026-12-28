#!/bin/bash
# queue of the second stage (logs/fq2.list, "z230:A z231:C .."): like fq.sh with 2700 scored rows per class and split (sgen4.sh) and tables chosen by what more rows buy per minute (slopeb.py, costs.py): C = the five hardest small tables, B = C + five more, A = B + ten more, V = the other 18, M = A without the five of C (stage 4).
# Five detached roles, each works through the list on its own: simc (copying generators, ARF, ARGN on the processor), simg (GANs, diffusion), cpu / gpu (evidence), cache (training data). A role waits for augz<N>.npz (extra real test rows, written by the first stage).
# usage: fq2.sh simc|simg|cpu|gpu|cache ; logs/fq2.stop stops every role after its current batch
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; D=scratch/donorlink; L=$D/logs; R=$1
C="T36,T23,T06,T14,T27"; B="$C T17,T31,T03,T25,T32"; A="$B T13,T16,T26,T08,T28 T15,T30,T33,T38,T19"; M="T17,T31,T03,T25,T32 T13,T16,T26,T08,T28 T15,T30,T33,T38,T19"; V="T20,T37,T07,T21,T18 T01,T35,T04,T10 T02,T05,T11,T12 T09,T22,T24,T29,T34"
export MCZ=3000
while true; do
 [ -e $L/fq2.stop ] && { echo "$(date) $R stopped" >> $L/fq2.log; exit 0; }
 E=($(cat $L/fq2.list)); I=-1; for i in ${!E[@]}; do [ -e $L/${E[$i]%%:*}.$R.done ] || { I=$i; break; }; done
 [ $I -lt 0 ] && { sleep 20; continue; }
 Q=${E[$I]}; Z=${Q%%:*}; k=${Q##*:}; N=${Z#z}; export TGS="${!k}"; export TB=${TGS// /,}
 if [ ! -e $L/s1.done ] || [ ! -e $D/augz$N.npz ]; then sleep 10; continue; fi
 # pools at most two batches ahead of the evidence
 case $R in simc|simg) if [ $I -ge 2 ]; then q=${E[$((I-2))]%%:*}; until [ -e $L/$q.gpu.done ]; do sleep 10; [ -e $L/fq2.stop ] && break; done; fi;; esac
 [ -e $L/fq2.stop ] && continue
 echo "$(date) start $Z $k $R" >> $L/fq2.log
 case $R in
  simc) W=5 bash $D/sgen4.sh $Z half; W=3 bash $D/sgen4.sh $Z arf & W=${WA:-5} bash $D/sgen4.sh $Z argn & wait;;
  simg) bash $D/sgen4.sh $Z gan & bash $D/sgen4.sh $Z ddpm & wait;;
  cpu) until [ -e $L/${Z}_half.done ]; do sleep 5; done; W1=3 W2=3 W3=2 bash $D/sev2.sh $Z cpu > $L/${Z}_runcpu.out 2>&1;;
  gpu) until [ -e $L/${Z}_half.done ]; do sleep 5; done; bash $D/sev2.sh $Z gpu > $L/${Z}_rungpu.out 2>&1;;
  cache) J=${JC:-4} bash $D/sev2.sh $Z cache > $L/${Z}_runcache.out 2>&1;;
 esac; date > $L/$Z.$R.done; echo "$(date) end $Z $k $R" >> $L/fq2.log; done
