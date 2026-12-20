# memtok-vlm

Learned memory compression for a VLM on FindingDory: a Perceiver squeezes each frame's 64 frozen
Qwen2.5-VL-3B vision tokens into M = 4 memory tokens, and the Qwen LLM (frozen, then LoRA) answers
with frame indices. Design and rules: `memtok-vlm-proposal.pdf` (project files) — the spec wins over this README.

Code lives here; data, features, checkpoints live under `$MEMTOK_ROOT` (default `$SCRATCH/memtok`).

## HPC setup (once)

```bash
git clone https://github.com/NeelGaji/memtok-vlm.git && cd memtok-vlm
module load anaconda3            # or your cluster's conda module
conda create -p $SCRATCH/envs/memtok python=3.10 -y && conda activate $SCRATCH/envs/memtok
pip install -r requirements.txt
python -c "import memtok; print('ok')"
pytest -q tests                  # 17 tests, CPU only, tiny random Qwen (no downloads)
```
Edit `scripts/slurm/env.sh` once (module/conda lines; `--gres` lines in the sbatch files if your
cluster needs a GPU type). `myquota` first: features are 25.2 MB per episode.

## Step 1: data (CPU, needs internet)

```bash
export MEMTOK_ROOT=$SCRATCH/memtok HF_HOME=$SCRATCH/memtok/hf_cache
python -m memtok.data.download        # annotations (no 32 GB zip) + 96-frame videos
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-VL-3B-Instruct')"
python -m memtok.data.verify          # writes docs/data_verification.md + docs/verify_crops/*.png
python -m memtok.data.splits --seed 0 # writes data/splits/*.jsonl  -> commit these
bash scripts/vendor_official_metrics.sh   # official metric code -> commit memtok/eval/official_eval.py
```
(or `sbatch scripts/slurm/download.sbatch` if compute nodes have internet). **Look at the crops**:
the index printed on frame k must equal k. If not, stop (spec rule 9).

## Step 2: gate (GPU)

```bash
git checkout -b exp/1220-gate
sbatch scripts/slurm/extract.sbatch gate                 # gate episodes only, ~minutes
sbatch --dependency=afterok:<extract_job_id> scripts/slurm/gate.sbatch   # G1 -> gate -> blind -> report
```
`results/gate_report_gate-s0.json` holds G2/G3/G4. `GATE_PASS_spec` is the spec's rule (train loss);
`GATE_PASS_strict` also requires the blind gap on held-out episodes.
If G2/G3 fail with a frozen LLM, try once with LoRA: `configs/gate_lora.yaml` vs `configs/gate_lora_blind.yaml`.

## Step 3: full runs

```bash
sbatch --array=0-3 scripts/slurm/extract.sbatch all      # train_16k + val_eval_1k features
git checkout main && git checkout -b exp/1221-main-s0
sbatch scripts/slurm/train.sbatch configs/main.yaml main-s0 0
sbatch scripts/slurm/eval.sbatch main-s0 val_eval_1k     # re-score a finished run
```
Each run writes `$MEMTOK_ROOT/runs/<run_name>/` and appends a row to `results/runs.csv`.

## Layout
```
configs/                 base.yaml + one diff per experiment (gate, main, abl_*, ctrl_*)
memtok/data/             download, verify (T-A1), splits (T-A3), dataset, video
memtok/features/         extract.py (T-A2): frozen ViT+merger -> [96, 64, 2048] fp16 per episode
memtok/models/           compressor.py (perceiver | meanpool | identity), memtok_model.py
memtok/train.py          stage 1 (compressor) + stage 2 (compressor + LoRA) + eval
memtok/eval/             metrics (official), generate (greedy KV cache), evaluate
memtok/g1_check.py       gate G1 on real Qwen with random features
memtok/gate_report.py    gate G2-G4
scripts/slurm/           env.sh + sbatch files
```

## Implementation notes (deviations to know about)
- Only the LLM decoder is kept after loading, so the LoRA regex is relative to it:
  `^layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$` (asserted to match 7 x n_layers modules).
- `lm_head` is applied only at answer positions (saves memory for the 6.4k-token C-full prompts).
- Compressor gain is initialised from the first training batch so output RMS = raw feature RMS.
- Blind runs zero the whole memory token (timestep embedding included); text tags stay.
- Eval decodes one question at a time (batch 1); a test checks KV-cache decoding equals full recompute.
