#!/bin/bash
# WISDM fused 12-channel + SimCLR + SFCN
# Channels: phone_acc_xyz + phone_gyro_xyz + watch_acc_xyz + watch_gyro_xyz
#SBATCH --job-name=w12_sc_sf
#SBATCH --output=slurm_%j_w12_sc_sf.out
#SBATCH --error=slurm_%j_w12_sc_sf.err
#SBATCH --partition=gpu-preempt
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --gres=gpu:1
## SBATCH -A <ACCOUNT>

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$CODE_ROOT"

export FRAMEWORK=simclr
export BACKBONE=SFCN
export WISDM_DIR="${WISDM_DIR:-$PROJECT_ROOT/dataset/raw/wisdm-dataset}"
export WISDM_DATA_DIR="$WISDM_DIR"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-70}"
export LINCLS_EPOCHS="${LINCLS_EPOCHS:-70}"
export CUDA_ID="${CUDA_ID:-0}"

exec bash "$CODE_ROOT/sbatch/snnhar_ssl_run_wisdm12.sh"
