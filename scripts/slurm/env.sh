# Sourced by every sbatch script. Edit THIS file once for your cluster; nothing else should need edits.
# NYU HPC: if you use Singularity + overlay instead of conda, replace the conda lines with your
# `singularity exec --nv --overlay ...` wrapper (see README "HPC setup").
module purge 2>/dev/null || true
module load anaconda3/2024.02 2>/dev/null || module load anaconda3 2>/dev/null || true
if [ -f "$SCRATCH/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "${MEMTOK_ENV:-$SCRATCH/envs/memtok}"   # env lives on scratch (home quota is small)

export MEMTOK_ROOT=${MEMTOK_ROOT:-$SCRATCH/memtok}
export HF_HOME=$MEMTOK_ROOT/hf_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}       # compute nodes: use the cache filled on the login node
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=${WANDB_MODE:-offline}
export PYTHONUNBUFFERED=1
mkdir -p "$MEMTOK_ROOT" logs
cd "${SLURM_SUBMIT_DIR:-.}"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1) sha=$(git rev-parse --short HEAD) branch=$(git rev-parse --abbrev-ref HEAD)"
