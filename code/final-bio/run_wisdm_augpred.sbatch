#!/bin/bash
#SBATCH --job-name=wisdm_snn_augpred
#SBATCH --output=augpred-%j.out
#SBATCH --error=augpred-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --partition=gpu-preempt
#SBATCH --qos=short
# 2080 Ti (~11GB): shorter queues on Unity gpu-preempt; use gpu:a100:1 if OOM
#SBATCH --gres=gpu:2080ti:1

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$REPO_DIR/../.." && pwd)"
cd "${REPO_DIR}"

echo "Job started at: $(date)"
echo "Running on host: $(hostname)"
echo "Working dir: $(pwd)"

# Optional diagnostics
nvidia-smi || true

# Activate environment
if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
  source "$PROJECT_ROOT/.venv/bin/activate"
else
  source .venv/bin/activate
fi

# Ensure output folders exist
mkdir -p log results plot slurm_logs run_logs

RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="run_logs/wisdm_augpred_${RUN_TS}.log"

python main_ssl.py \
  --dataset wisdm \
  --framework augpred \
  --backbone SFCN \
  --tau 0.75 \
  --thresh 0.5 \
  --cases random \
  --device Phones \
  --wisdm_data_dir "$PROJECT_ROOT/dataset/raw/wisdm-dataset" \
  --pretrain_epochs 70 \
  --lincls_epochs 70 \
  --early_stop_patience 0 \
  --early_stop_min_delta 0.0 \
  --batch_size 64 \
  --lr 1e-3 \
  --lr_cls 1e-3 \
  --augpred_transforms t_flip,perm,t_warp \
  2>&1 | tee "${RUN_LOG}"

echo "Job finished at: $(date)"
echo "Run log saved to: ${RUN_LOG}"
