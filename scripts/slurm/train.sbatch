#!/bin/bash
#SBATCH --job-name=memtok-train
#SBATCH --gres=gpu:1                 # EDIT if needed, e.g. gpu:a100:1 or gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch scripts/slurm/train.sbatch configs/main.yaml main-s0 0 [extra args, e.g. --init_from DIR]
set -euo pipefail
source scripts/slurm/env.sh
CFG=$1; RUN=$2; SEED=${3:-0}; shift 3 || true
python -m memtok.train --config "$CFG" --run_name "$RUN" --seed "$SEED" "$@"
