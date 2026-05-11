# Project_SNN

This package is the submission handoff for the final 690R bio-markers project. It contains the source snapshot used for the WISDM experiments, the raw dataset, the cached processed data, and a compact metric summary for the report.

## Package Layout

- `code/final-bio/`: source code, launch scripts, preprocessing, models, and training utilities.
- `dataset/raw/wisdm-dataset/`: raw WISDM files and metadata.
- `dataset/processed/data/`: cached WISDM-derived files used by the preprocessing pipeline.
- `results/`: summary metric files only. No run logs or checkpoint dumps are stored here.
- `requirements.txt`: top-level dependency list for recreating the environment.

## What Is Inside the Code Folder

- `main_ssl_research.py`: research entrypoint for the WISDM experiments with selectable encodings, preprocessing, and backbones.
- `trainer_research.py`: WISDM-specific self-supervised training and downstream evaluation flow.
- `trainer.py`: shared training and evaluation engine with sparsity tracking, linear evaluation, and class-balanced loss options.
- `input_encoding_research.py`: temporal encodings used in the research runs, including Poisson rate, step forward, and moving window.
- `data_preprocess/data_preprocess_wisdm_research.py`: WISDM resampling, motion/gravity decomposition, and channel assembly.
- `models/`: backbone implementations, loss functions, the residual CNN family, and the spiking transformer stack.
- `sbatch/`: Slurm launch scripts and shell wrappers used for the reported experiments.
- `tools/`: helper scripts for comparing runs and summarizing results.

## Setup

The package is designed to be unpacked anywhere and used from the extracted `Project_SNN` directory. No lab-specific absolute paths are required.

```bash
cd Project_SNN
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt
```

If you need a specific PyTorch CUDA wheel, install that first, then install the remaining requirements.

## Quick Checks

After installation, confirm that Python can import the core dependencies and see the bundled WISDM data:

```bash
cd Project_SNN/code/final-bio
python -c "import torch; print(torch.__version__)"
python main_ssl_research.py --help
```

The code resolves the bundled dataset automatically from `Project_SNN/dataset/raw/wisdm-dataset`. The `code/final-bio/wisdm-dataset` and `code/final-bio/data` links are kept for convenience, but the package does not depend on them for the main WISDM runs.

## Example Runs

The most reproducible way to run the project is to start from `code/final-bio` and use the portable Python entrypoints.

### Research WISDM run

This is the research-style WISDM configuration used for the report:

```bash
cd Project_SNN/code/final-bio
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

### Conventional baseline run

Use the standard SSL entrypoint when you want the non-research defaults:

```bash
cd Project_SNN/code/final-bio
python main_ssl.py \
  --dataset wisdm \
  --cases random \
  --device Watch \
  --framework simclr \
  --backbone SResNet1D
```

### Portable shell wrapper

The repository also includes portable shell wrappers that resolve the project root automatically:

```bash
cd Project_SNN/code/final-bio
bash run_wisdm_simclr_snn.sh
```

### Fused 12-channel WISDM run

For the fused 12-channel pipeline:

```bash
cd Project_SNN/code/final-bio
python wisdm12_ssl/run_ssl_wisdm12.py \
  --framework simclr \
  --backbone SResNet1D
```

## What Each Part Does

- `main.py`: supervised training and evaluation for the standard HAR baselines.
- `main_ssl.py`: SSL pretraining plus downstream linear evaluation for the standard WISDM pipeline.
- `main_ssl_research.py`: research entrypoint with the extra WISDM preprocessing and input-encoding options used in the report.
- `trainer.py`: shared training loop, linear probing, sparsity tracking, and loss helpers.
- `trainer_research.py`: research-specific WISDM preprocessing and temporal-encoding routing.
- `data_preprocess/`: dataset loaders, sliding-window utilities, and WISDM preprocessing logic.
- `wisdm12_ssl/`: fused 12-channel WISDM preprocessing and training entrypoints.
- `models/`: backbone networks and loss definitions.
- `tools/`: helper scripts for summarizing or comparing runs.
- `sbatch/`: Slurm launchers kept for provenance; they are optional and not needed for local reproduction.

## How To Modify Experiments

- Change the backbone with `--backbone` to compare `SResNet1D`, `SNN_Transformer`, `iSpikformer`, `ViT1D`, or other supported options.
- Change the training objective with `--framework` to compare `simclr`, `byol`, `nnclr`, `simsiam`, `tstcc`, or `augpred`.
- Change spike behavior with `--input_encoding` and the related encoding arguments.
- Change WISDM preprocessing with `--bio_filter_mode`, `--bio_resample_hz`, `--bio_window_seconds`, and `--bio_stride_seconds`.
- Change downstream evaluation with `--lincls_loss`, `--lincls_head`, `--lincls_finetune_backbone`, and the `lincls_*` knobs.
- Enable or disable sparsity reporting with `--report_sparsity`.

The core Python source is kept unchanged so the same scripts can be rerun and compared. Most experiment variation comes from command-line flags or the shell wrappers in `sbatch/`.

## Results Summary

The file `results/final_metrics.md` records the key final metrics used in the report. The companion CSV file stores the same values in table form for easy reuse.

## Notes

- Run logs, plots, and checkpoint-heavy outputs are intentionally omitted from the top-level `results/` folder.
- Runtime outputs are created under `code/final-bio/results/` and `code/final-bio/plot/` when you run the training scripts.
- The portable Python entrypoints auto-discover the bundled WISDM data. If you want to use an external copy of the dataset, set `WISDM_DATA_DIR`.
- Exact numbers can still vary slightly with hardware, dependency versions, and random seeds.
