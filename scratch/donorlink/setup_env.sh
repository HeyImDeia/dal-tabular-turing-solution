#!/bin/bash
# Everything the pipeline needs besides the competition data: three Python 3.11 environments with the exact package versions of scratch/donorlink/env, TabICL 2.2.1 (unpacked in scratch/challenge/icldeps, not installed) and its two public checkpoints of February 12, 2026 (checked by sha256).
# Git Bash on Windows or Linux ; needs uv (https://docs.astral.sh/uv/), curl, an NVIDIA card with a driver for CUDA 13, about 25 GB of disk. What is there already is left as it is. On Linux every environment gets a link Scripts -> bin, because the scripts call .venv/Scripts/python.
# usage: bash scratch/donorlink/setup_env.sh [main|gen|llm|tabicl|check ..]   (default: all of them, one after another)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; E=scratch/donorlink/env; C=scratch/challenge; TH=https://download.pytorch.org/whl
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) B=Scripts;; *) B=bin;; esac
die() { echo "ERROR $*"; exit 1; }
make() { # folder, package list, index of the torch build
 [ -d $1/$B ] || uv venv -q --python 3.11 $1 || die "environment $1"
 [ $B = Scripts ] || [ -e $1/Scripts ] || ln -s bin $1/Scripts
 [ -e $1/packages.done ] || { grep -v '^#' $2 > $1/packages.txt; uv pip install -q --python $1/$B/python -r $1/packages.txt --extra-index-url $3 --index-strategy unsafe-best-match || die "packages of $1"; date > $1/packages.done; }; echo "$1 ready"; }
tabicl() { local f h
 [ -d $C/icldeps/tabicl ] || { mkdir -p $C/icldeps; uv pip install -q --no-deps --target $C/icldeps --python .venv/$B/python tabicl==2.2.1 einops==0.8.1 huggingface_hub==0.36.0 tokenizers==0.22.2 pyyaml==6.0.3 || die TabICL; }
 for f in classifier regressor; do [ -s $C/tabicl-$f-v2-20260212.ckpt ] || { curl -sfL -m 1500 https://huggingface.co/jingang/TabICL/resolve/main/tabicl-$f-v2-20260212.ckpt -o $C/$f.part && mv $C/$f.part $C/tabicl-$f-v2-20260212.ckpt || die "checkpoint $f"; }; done
 printf '%s  %s\n' bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0 $C/tabicl-classifier-v2-20260212.ckpt 0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a $C/tabicl-regressor-v2-20260212.ckpt | sha256sum -c - || die "a checkpoint is not the file we used"; }
check() { # imports of every environment, graphics card, competition data
 PYTHONPATH=. .venv/Scripts/python -c "import sys,numpy,pandas,scipy,sklearn,numba,lightgbm,xgboost,torch;sys.path.insert(0,'$C/icldeps');import tabicl;print('main: python',sys.version.split()[0],'torch',torch.__version__,'xgboost',xgboost.__version__,'graphics card',torch.cuda.is_available())" || die "main environment"
 .venv-gen/Scripts/python -c "import arfpy,pandas;print('gen: arfpy ok')" || die ".venv-gen"; .venv-llm/Scripts/python -c "import mostlyai.engine,torch;print('llm: mostlyai-engine ok, graphics card',torch.cuda.is_available())" || die ".venv-llm"
 PYTHONPATH=. .venv/Scripts/python -c "from src.data import TABLES,read_table;print('data:',len(TABLES),'tables,',sum(len(read_table(T).y) for T in TABLES),'rows')" || die "competition data: put the files of 'kaggle competitions download -c dal-tabular-turing' into data/raw (unpacked)"; }
for s in ${*:-main gen llm tabicl check}; do case $s in main) make .venv $E/venv.txt $TH/cu128;; gen) make .venv-gen $E/venv-gen.txt $TH/cu128;; llm) make .venv-llm $E/venv-llm.txt $TH/cu130;; tabicl) tabicl;; check) check;; *) die "unknown part $s";; esac; done
