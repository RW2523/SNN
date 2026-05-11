#!/bin/bash
# Generic WISDM SSL dispatcher for the Project_SNN code snapshot.
# Example:
#   sbatch --export=ALL,FRAMEWORK=simclr,BACKBONE=SResNet1D sbatch/snnhar_wisdm_ssl.sbatch
# Shared dataset path is fixed in snnhar_ssl_run.sh.
#SBATCH --job-name=snnhar_wisdm_ssl
#SBATCH --output=slurm_%j_snnhar_ssl.out
#SBATCH --error=slurm_%j_snnhar_ssl.err
#SBATCH --partition=gpu-preempt
#SBATCH --qos=short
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
export FRAMEWORK="${FRAMEWORK:-simclr}"
export BACKBONE="${BACKBONE:-SResNet1D}"
export WISDM_DEVICE="${WISDM_DEVICE:-Phones}"
export WISDM_FEAT="${WISDM_FEAT:-fdiff}"
exec bash "$CODE_ROOT/sbatch/snnhar_ssl_run.sh"
