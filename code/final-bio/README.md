# Project_SNN Code Guide

This folder contains the source snapshot used for the project experiments. It is meant to be run from the extracted `Project_SNN/code/final-bio` directory, but the bundled WISDM dataset is resolved automatically from the package so you do not need to recreate lab-specific paths.

## Installation

From the top-level `Project_SNN` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt
```

If you already have a working environment, installing `requirements.txt` is enough.

## Data Layout

The WISDM data is bundled with the submission under:

```bash
Project_SNN/dataset/raw/wisdm-dataset
```

The code resolves that location automatically. If you want to use an external copy, set `WISDM_DATA_DIR` or pass `--wisdm_data_dir`.

## Main Entry Points

- `main.py`: supervised baseline training and evaluation.
- `main_ssl.py`: SSL pretraining plus downstream linear evaluation with the standard WISDM pipeline.
- `main_ssl_research.py`: research entrypoint with the WISDM-specific preprocessing and input-encoding options used in the report.
- `trainer.py`: shared training, evaluation, sparsity tracking, and classifier-head logic.
- `trainer_research.py`: research-specific WISDM preprocessing and temporal encoding routing.
- `data_preprocess/`: WISDM loaders, sliding-window utilities, and preprocessing helpers.
- `wisdm12_ssl/`: fused 12-channel WISDM preprocessing and training scripts.
- `models/`: backbone networks and loss definitions.
- `tools/`: summary and comparison helpers for experiment outputs.
- `sbatch/`: optional Slurm launchers kept for provenance.

## Portable Runs

The simplest way to run the project is to start from this directory and call the Python entrypoints directly.

### Standard SSL run

```bash
python main_ssl.py \
  --dataset wisdm \
  --cases random \
  --device Watch \
  --framework simclr \
  --backbone SResNet1D
```

### Research WISDM run

```bash
python main_ssl_research.py \
  --dataset wisdm \
  --cases random \
  --device Watch \
  --framework simclr \
  --backbone SNN_Transformer \
  --wisdm_feat raw \
  --input_encoding poisson_rate \
  --bio_filter_mode motion_gravity \
  --bio_source_hz 20 \
  --bio_resample_hz 30 \
  --bio_window_seconds 10 \
  --bio_stride_seconds 5 \
  --report_sparsity
```

### Supervised baseline

```bash
python main.py \
  --dataset wisdm \
  --cases random \
  --device Watch \
  --backbone SFCN
```

### Portable shell wrapper

```bash
bash run_wisdm_simclr_snn.sh
```

### Fused 12-channel WISDM

```bash
python wisdm12_ssl/run_ssl_wisdm12.py \
  --framework simclr \
  --backbone SResNet1D
```

## How To Modify Runs

- Change `--backbone` to compare `SResNet1D`, `SNN_Transformer`, `iSpikformer`, `ViT1D`, `SFCN`, or the other supported backbones.
- Change `--framework` to compare `simclr`, `byol`, `simsiam`, `nnclr`, `tstcc`, or `augpred`.
- Change `--input_encoding` to compare the temporal encodings used in the report.
- Change `--bio_filter_mode`, `--bio_resample_hz`, `--bio_window_seconds`, and `--bio_stride_seconds` to adjust the WISDM research preprocessing.
- Change `--lincls_head`, `--lincls_finetune_backbone`, `--lincls_loss`, and the `lincls_*` flags to adjust the downstream classifier.
- Use `WISDM_DATA_DIR=/path/to/wisdm-dataset` if you want to override the bundled dataset location.

## Runtime Outputs

When you run the scripts, temporary logs, checkpoints, and plots are written inside this folder tree:

- `results/`
- `plot/`
- `log/`

The top-level `Project_SNN/results/` directory is reserved for the summary metric files included with the submission.

## Acknowledgement

This code base is derived from the CL-HAR / SNN-HAR implementation and was extended for the WISDM experiments used in the report.
