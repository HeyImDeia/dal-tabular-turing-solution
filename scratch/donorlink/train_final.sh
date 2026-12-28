#!/bin/bash
# links and exact arithmetic (arith.sh), check of the inputs, training and last step of the final pipeline (called by run_final.sh). Model set F: lists from mklists.py (attribution and detector, each with trees and nets), run by sidelist.sh with a memory guard: XGBoost trees and nets side by side on the graphics card; every model and its settings are saved in mdl/.
# usage: train_final.sh links | check | lists | tilt | k3 | trees | nets | fuse NAME      (tilt step: TLZ = two V and two A batches of final_stage2.txt) ; env ST, SN, SD seeds of trees, nets and detector nets, SCALE for a quick test (mklists.py)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export PYTHONPATH=. PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; D=scratch/donorlink; P=".venv/Scripts/python -W ignore $D"; ST=${ST:-1}; SN=${SN:-1,2}; SD=${SD:-1}; TLZ=${TLZ:-234 235 239 243}
case $1 in
 links) bash scratch/links/links.sh $D/final_stage2.txt $D/post10_k2.npz scratch/links/lkf 3 && LKPF=$D/post10_k2.npz bash scratch/links/lk5run.sh $D/final_stage2.txt scratch/links/lkf scratch/links/lkf5 3 5 && LKPF=$D/post10_k2.npz bash scratch/links/arith.sh $D/final_stage2.txt scratch/links/lkf scratch/links/lkf5 scratch/links/lkx scratch/links/lkx5 ${AJ:-4};;
 check) LKPF=$D/post10_k2.npz bash scratch/links/checkin.sh scratch/links/lkx scratch/links/lkx5;;
 lists) LKDIR=scratch/links/lkx LK5DIR=scratch/links/lkx5 $P/mklists.py F $D/final_stage2.txt k2 $ST $SN $SD;;
 tilt) e=0; for z in $TLZ; do $P/qt.py z${z}8a qz$z all ${QJ:-4} && ls $D/qt/qz$z/*.npz > /dev/null || e=1; done; (exit $e);;
 k3) bash scratch/links/k3.sh scratch/links/lkx scratch/links/lkx5 k3 ${KJ:-2};;
 trees) bash $D/sidelist.sh lists/F_x.txt;;
 nets) bash $D/sidelist.sh lists/F_gpu.txt;;
 fuse) TILT=$(echo qz${TLZ// /,qz}) bash $D/fuse10.sh F "${ST//,/ }" "${SN//,/ }" "${SD//,/ }" $2 k3;;
esac
e=$?; ls $D/logs/*F[1-9][kcbav].failed 2>/dev/null && exit 1; exit $e
