#!/usr/bin/env bash
# Self-supervised spiking ResNet-1D on WISDM (phone IMU 6ch): SimCLR (NTXent) pretrain + linear probe.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$SCRIPT_DIR"
export PYTHONUNBUFFERED=1

python main_ssl.py \
  --dataset wisdm --device Phones --cases random \
  --framework simclr --backbone SResNet1D --criterion NTXent \
  --simclr_contrastive instance \
  --wisdm_feat fdiff \
  --wisdm_data_dir "$PROJECT_ROOT/dataset/raw/wisdm-dataset" \
  --tau 0.75 --thresh 0.5 \
  --aug1 jit_scal --aug2 perm_jit --p 128 --phid 128 \
  --pretrain_epochs 50 --lincls_epochs 50 \
  --batch_size 64 --lr 1e-3 --lr_cls 1e-3
