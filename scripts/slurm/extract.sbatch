#!/bin/bash
#SBATCH --job-name=memtok-extract
#SBATCH --gres=gpu:1                 # EDIT if your cluster needs a type, e.g. gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-0
# Usage: sbatch --array=0-3 scripts/slurm/extract.sbatch all     (4 shards in parallel)
#        sbatch scripts/slurm/extract.sbatch gate
set -euo pipefail
source scripts/slurm/env.sh
GROUP=${1:-gate}
python -m memtok.features.extract --split "$GROUP" --shard "${SLURM_ARRAY_TASK_ID:-0}" --num_shards "${SLURM_ARRAY_TASK_COUNT:-1}"
