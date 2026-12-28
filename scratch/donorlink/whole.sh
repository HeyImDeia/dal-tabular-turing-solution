#!/bin/bash
# EVERYTHING IN ONE COMMAND, from the competition data to the file NAME: calls the drivers of the guide (REPRODUCE.md) one after another. Every driver skips what is finished, so after an interruption the same command goes on where it stopped.
# usage: whole.sh NAME     NAME = NX18, NX19, NX20, NX21, NX22 or NX23 ; every file is built on top of the one before it, so all files up to NAME come out (submissions/<NAME>.csv) ; progress in logs/final.log ; needs setup_env.sh and data/raw
# time on one RTX 5080 with 16 threads and 32 GB: NX18 about 40 hours, NX19 +2, NX20 +18, NX21 +12, NX22 +17 (60 to 75 minutes for every batch of final_stage4.txt, 1.5 hours of training), NX23 +5 (training only)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; D=scratch/donorlink; L=$D/logs; U=$1; mkdir -p $L; case "$U" in NX18|NX19|NX20|NX21|NX22|NX23) ;; *) echo "usage: whole.sh NX18|NX19|NX20|NX21|NX22|NX23"; exit 1;; esac
unset $(cat $D/nx2[123]_settings.sh | sed -n 's/^export \(.*\)/\1/p' | sed 's/ *#.*//' | grep -o '\b[A-Z][A-Z0-9]*=' | tr -d =) XSTEPS   # settings left in this terminal by a quick check must not reach the build
trap 'trap - INT TERM; kill 0' INT TERM   # Ctrl-C: the workers in the background stop too
say() { echo "$(date '+%m-%d %H:%M:%S') whole: $*" | tee -a $L/final.log; }
ready() { [ -s submissions/$1.csv ] || { say "ERROR $1 is not finished, see the messages above"; exit 1; }; say "$1 is ready: submissions/$1.csv"; [ $U != $1 ] || exit 0; }
nx20() { bash $D/more.sh sim > $L/more_sim.out 2>&1 & local a=$!; bash $D/more2.sh follow > $L/more2_follow.out 2>&1 & local b=$!; bash $D/more5.sh NX20; local e=$?; wait $a $b; return $e; }   # batches, their inputs and the training that waits for both
nx21() ( bash scratch/kumo/get.sh && . $D/nx21_settings.sh && bash $D/more6.sh NX20 NX21 inputs twins $XSTEPS && bash $D/more6.sh NX20 NX21 last )   # own process: the settings must not reach the next file
nx22() { local s; for s in sim join train last; do bash $D/more7.sh $s || return 1; done; }
nx23() { bash $D/more8.sh train && bash $D/more8.sh last; }
say "start, up to $U"
[ -s submissions/NX18.csv ] || bash $D/run_final.sh NX18; ready NX18
[ -s submissions/NX19.csv ] || bash $D/improve.sh NX19 NX18; ready NX19
[ -s submissions/NX20.csv ] || nx20; ready NX20
[ -s submissions/NX21.csv ] || nx21; ready NX21
[ -s submissions/NX22.csv ] || nx22; ready NX22
[ -s submissions/NX23.csv ] || nx23; ready NX23
