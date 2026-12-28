#!/bin/bash
# runs a side job that can be continued after a stop: starts it when START GB of memory are free (memfree.ps1), stops it below MIN GB (so that the batch queue never runs out of memory), tries again until the command succeeds; gives up after three failures of its own. Of several side jobs only the one started last gives way, the others look again a few seconds later; below 1 GB every job stops. The command must contain the text PATTERN.
# on Linux the free memory comes from /proc/meminfo and a stop ends the command and its children
# usage: memrun.sh PATTERN START MIN DONEFILE "command"   (DONEFILE in scratch/donorlink/logs, written at the end)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; D=scratch/donorlink; L=$D/logs; bad=0; mkdir -p $L/run; WIN=$(command -v powershell.exe); free() { if [ -n "$WIN" ]; then powershell.exe -NoProfile -ExecutionPolicy Bypass -File $D/memfree.ps1 < /dev/null | tr -d '\r'; else awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo; fi; }
last() { for f in $(ls -t $L/run 2>/dev/null); do q=$(cat $L/run/$f 2>/dev/null); if [ -n "$q" ] && kill -0 $q 2>/dev/null; then echo $f; return; else rm -f $L/run/$f; fi; done; }
until [ -e $L/$4 ]; do
 # two side jobs never start within a minute of each other (lock directory), so that each sees the memory the other one takes
 while true; do m=$(free); if [ "${m:-0}" -ge $2 ]; then find $L/memrun.lock -maxdepth 0 -mmin +1.2 -exec rmdir {} \; 2>/dev/null; mkdir $L/memrun.lock 2>/dev/null && break; fi; sleep 20; done
 echo "$(date) start $4 with $m GB free" >> $L/memrun.log; bash -c "$5" & p=$!; stop=0; echo $$ > $L/run/$4
 while kill -0 $p 2>/dev/null; do m=$(free); if [ "${m:-9}" -lt $3 ]; then
   if [ "${m:-9}" -lt 1 ] || [ "$(last)" = "$4" ]; then stop=1; echo "$(date) stop $4 at $m GB" >> $L/memrun.log; if [ -n "$WIN" ]; then powershell.exe -NoProfile -ExecutionPolicy Bypass -File $D/killmatch.ps1 -Pat "$1" < /dev/null > /dev/null; else pkill -P $p; kill $p 2>/dev/null; fi; break; fi; sleep 5; fi; sleep 2; done
 wait $p; e=$?; rm -f $L/run/$4
 if [ $stop = 1 ]; then sleep 120
 elif [ $e = 0 ]; then date > $L/$4; echo "$(date) done $4" >> $L/memrun.log
 else bad=$((bad+1)); echo "$(date) ERROR $4 failed $bad times" >> $L/memrun.log; [ $bad -ge 3 ] && exit 1; sleep 5; fi; done
