#!/bin/bash
#SBATCH --job-name=memtok-baseline
#SBATCH --gres=gpu:1                 # EDIT if needed
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch scripts/slurm/baseline.sbatch 16 b0-16
#        sbatch scripts/slurm/baseline.sbatch 96 b1 --model yali30/findingdory-qwen2.5-VL-3B-finetuned --prompt_file prompts/official.txt
set -euo pipefail
source scripts/slurm/env.sh
FR=$1; RUN=$2; shift 2
python -m memtok.eval.baseline_zeroshot --frames "$FR" --run_name "$RUN" "$@"
