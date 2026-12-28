#!/bin/bash
# queue of the final pipeline (logs/fq.list, one line, "z150:s z152:m .."; s = 12 small tables, m = 9 medium, r = the other 17). Five detached roles, each works through the list on its own: simc (copying generators, ARF, ARGN on the processor), simg (GANs, diffusion), cpu / gpu (evidence), cache (training data).
# batches z150 to z199 = first stage: half layout, no test rows used at all (augz<N>.npz is empty, noaug.py), one ARF and one ARGN copy per world. Batches from z230 on = second stage: quarter layout, extra real test rows chosen by the first stage (s1fin.sh writes augz<N>.npz; a role waits for the file).
# usage: fq.sh simc|simg|cpu|gpu|cache ; logs/fq.stop stops every role after its current batch
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; D=scratch/donorlink; L=$D/logs; R=$1
s="T06,T17,T27,T31,T25,T03 T13,T23,T14,T16,T26,T36"; m="T08,T15,T28,T30,T32 T20,T33,T37,T38"; r="T02,T04,T07,T10,T21,T35 T01,T05,T11,T12,T18,T19 T09,T22,T24,T29,T34"
while true; do
 [ -e $L/fq.stop ] && { echo "$(date) $R stopped" >> $L/fq.log; exit 0; }
 E=($(cat $L/fq.list)); I=-1; for i in ${!E[@]}; do [ -e $L/${E[$i]%%:*}.$R.done ] || { I=$i; break; }; done
 [ $I -lt 0 ] && { sleep 20; continue; }
 B=${E[$I]}; Z=${B%%:*}; k=${B##*:}; N=${Z#z}; export TGS="${!k}"; export TB=${TGS// /,}
 if [ ! -e $D/augz$N.npz ]; then sleep 10; continue; fi
 # pools at most two batches ahead of the evidence
 case $R in simc|simg) if [ $I -ge 2 ]; then q=${E[$((I-2))]%%:*}; until [ -e $L/$q.gpu.done ]; do sleep 10; [ -e $L/fq.stop ] && break; done; fi;; esac
 [ -e $L/fq.stop ] && continue
 if [ $N -ge 200 ]; then export MCZ=3000 KAG=2 NRA=1000 NPA=225; else export MCZ=2000 KAG=1 NRA=1500 NPA=450; fi
 echo "$(date) start $Z $k $R" >> $L/fq.log
 case $R in
  simc) W=5 bash $D/sgen3.sh $Z half; W=3 bash $D/sgen3.sh $Z arf & W=${WA:-5} bash $D/sgen3.sh $Z argn & wait;;
  simg) bash $D/sgen3.sh $Z gan & bash $D/sgen3.sh $Z ddpm & wait;;
  cpu) until [ -e $L/${Z}_half.done ]; do sleep 5; done; W1=3 W2=3 W3=2 bash $D/sev2.sh $Z cpu > $L/${Z}_runcpu.out 2>&1;;
  gpu) until [ -e $L/${Z}_half.done ]; do sleep 5; done; bash $D/sev2.sh $Z gpu > $L/${Z}_rungpu.out 2>&1;;
  cache) J=5 bash $D/sev2.sh $Z cache > $L/${Z}_runcache.out 2>&1;;
 esac; date > $L/$Z.$R.done; echo "$(date) end $Z $k $R" >> $L/fq.log; done
