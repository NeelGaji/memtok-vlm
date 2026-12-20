#!/bin/bash
#SBATCH --job-name=memtok-eval
#SBATCH --gres=gpu:1                 # EDIT if needed
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch scripts/slurm/eval.sbatch main-s0 val_eval_1k
set -euo pipefail
source scripts/slurm/env.sh
python -m memtok.eval.evaluate --run_name "$1" --split "${2:-val_eval_1k}"
