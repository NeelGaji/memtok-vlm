#!/bin/bash
#SBATCH --job-name=memtok-dl
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# CPU-only. Needs internet on the node; if compute nodes have none, run the python lines on a login node instead.
set -euo pipefail
export HF_HUB_OFFLINE=0
source scripts/slurm/env.sh
python -m memtok.data.download
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-VL-3B-Instruct')"
python -m memtok.data.verify
python -m memtok.data.splits --seed 0
