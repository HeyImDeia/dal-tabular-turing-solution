#!/bin/bash
# side jobs one after another from a list file that may be changed at any time: the first line whose done file is missing runs next (through memrun.sh). Line: NAME START_GB MIN_GB COMMAND... ; ends when the list holds the line "end" and everything before it is done
# usage: sidelist.sh LISTFILE   (in scratch/donorlink; the command line of a job must be a python call of a script in donorlink with the name as one of its arguments (or as an extra last argument); only such processes are stopped)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1; W=scratch/donorlink; L=$W/logs
while true; do j=""; while read -r n a b c; do case "$n" in ''|'#'*) continue;; end) j=end; break;; esac; [ -e $L/$n.done ] || [ -e $L/$n.failed ] || { j="$n $a $b $c"; break; }; done < $W/$1
 [ "$j" = end ] && break; [ -z "$j" ] && { sleep 20; continue; }
 read -r n a b c <<< "$j"; bash $W/memrun.sh "python.*donorlink.* $n( |$)" $a $b $n.done "$c >> $L/$n.log 2>&1" || touch $L/$n.failed; done; echo "$(date) list $1 finished" >> $L/memrun.log
