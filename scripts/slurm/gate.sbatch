#!/bin/bash
#SBATCH --job-name=memtok-gate
#SBATCH --gres=gpu:1                 # EDIT if needed
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Whole gate in one job: G1 (random feats) -> gate run -> blind run -> report. Run on branch exp/<MMDD>-gate.
# Faster alternative with 2 GPUs: submit train.sbatch for gate.yaml and gate_blind.yaml separately,
# then run `python -m memtok.gate_report --real gate-s0 --blind gate-blind-s0` on the login node.
set -euo pipefail
source scripts/slurm/env.sh
python -m memtok.g1_check --config configs/gate.yaml
python -m memtok.train --config configs/gate.yaml --run_name gate-s0 --seed 0
python -m memtok.train --config configs/gate_blind.yaml --run_name gate-blind-s0 --seed 0
python -m memtok.gate_report --real gate-s0 --blind gate-blind-s0
