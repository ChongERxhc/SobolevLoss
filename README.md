# Reconstruction-Based Sobolev Supervision for Time Series Forecasting

Official code for the paper "Reconstruction-Based Sobolev Supervision for Time
Series Forecasting".

This package provides long-term time-series forecasting experiments for training
forecasting models with Sobolev-style objectives. The repository provides
baseline experiments and the BB2 loss with either a fixed smoothing bandwidth
or a dataset-specific white-noise bandwidth.

The project supports only the `long_term_forecast` task. The main entry point
is `run.py`, and the active experiment implementation is
`Exp_Long_Term_Forecast`.

## Supported Experiments

The included experiment scripts cover:

- Datasets: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `Electricity`, `Traffic`, and
  `Weather`
- Models: `Autoformer`, `DLinear`, `PatchTST`, `TimesNet`, `iTransformer`,
  `TQNet`, and `CycleNet`
- Prediction lengths: `96`, `192`, `336`, and `720`

The supported loss modes are:

- `base`: the standard forecasting objective (MSE in the reported baseline
  experiments)
- `bb1`: the original forecasting loss with first-order derivative
  supervision (the reported BB1 setting)
- `bb2`: Reconstruction-Based Sobolev Supervision, combining smoothed-signal
  and residual terms with an optional first-order derivative term (the
  proposed method)

The implementation also supports optional second-order derivative
supervision. The included BB2 experiment scripts for the reported method set
`loss_a2=0`.

## Installation

Create a Conda environment named `tslib` with Python 3.11:

```bash
conda create -n tslib python=3.11 -y
conda activate tslib
```

Install PyTorch for the CUDA version available on your machine. For example:

```bash
pip install torch==2.5.1
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Verify the installation:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast; print('import ok')"
```

## Data Preparation

The datasets are not included in this repository. All seven datasets are public
benchmarks. Download the preprocessed versions released by the
[Time-Series-Library (TSLib)](https://github.com/thuml/Time-Series-Library)
from [Google Drive](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing),
[Baidu Drive](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy), or
[Hugging Face](https://huggingface.co/datasets/thuml/Time-Series-Library), and
place the files under `./dataset/`. With the Hugging Face CLI:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download thuml/Time-Series-Library --repo-type dataset \
  --include "ETT-small/*" "electricity/*" "traffic/*" "weather/*" \
  --local-dir ./dataset
```

The resulting layout is:

```text
dataset/
|-- ETT-small/
|   |-- ETTh1.csv
|   |-- ETTh2.csv
|   |-- ETTm1.csv
|   `-- ETTm2.csv
|-- electricity/
|   `-- electricity.csv
|-- traffic/
|   `-- traffic.csv
`-- weather/
    `-- weather.csv
```

The original data sources are
[ETDataset](https://github.com/zhouhaoyi/ETDataset) (ETTh1, ETTh2, ETTm1, and
ETTm2) and the [Autoformer](https://github.com/thuml/Autoformer) data release
(Electricity, Traffic, and Weather).

The data loaders normalize the training data and construct the train,
validation, and test splits used by the experiment class.

## Run DLinear Directly

The following command trains DLinear on ETTh1 with input length 96, prediction
length 96, and the BB2 white-noise configuration reported in
`result/combined_results.csv`:

```bash
conda activate tslib

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96_h-wn_m_a0-09_ar-01_m-0125_a1-01125 \
  --model DLinear \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 0.1125 \
  --loss_a2 0 \
  --h_mode wn \
  --num_workers 0 \
  --fix_seed 2023 \
  --no_save \
  --output_pred \
  --results ./exp_results/ours \
  --checkpoints ./checkpoints \
  --gpu 0
```

Use `--sobolev_loss_mode base` to run the original forecasting objective. For
BB2, `--loss_a0`, `--loss_ar`, `--loss_a1`, and `--loss_a2` control the loss
weights, while `--h_mode` selects the smoothing-bandwidth strategy.

## Run Experiment Scripts

### Run the DLinear Script

Each dataset/model script runs all four prediction lengths: `96`, `192`,
`336`, and `720`. For example, run the ETTh1 DLinear BB2 experiments on GPU 0:

```bash
conda activate tslib

RESULTS_DIR=./exp_results/ours \
CHECKPOINTS_DIR=./checkpoints \
PYTHON_BIN=python \
bash scripts/ours/ETTh1_script/DLinear_bb2_wn_m.sh 0
```

The final argument is the GPU index. Set `RERUN=1` when completed experiments
must be run again:

```bash
RERUN=1 bash scripts/ours/ETTh1_script/DLinear_bb2_wn_m.sh 0
```

The corresponding baseline script is:

```bash
RESULTS_DIR=./exp_results/baseline \
bash scripts/baseline/ETTh1_script/DLinear_MSE_baseline.sh 0
```

## Generate the BB2 Scripts

The files under `scripts/ours/` are generated from the baseline scripts and
the selected BB2 parameters in `result/combined_results.csv`:

```bash
python scripts/generate_ours_scripts.py
```

Generated scripts save `input.npy`, `pred.npy`, and `true.npy` by default. To
generate scripts without these arrays:

```bash
python scripts/generate_ours_scripts.py --no-output-npy
```

## Training-Time Tests

The time-test script derives one-epoch baseline and BB2 commands from the
same baseline scripts and CSV parameters. It covers all seven models by
default and writes one wide comparison table:

```bash
python scripts/run_time_test.py --gpu 0
```

Use `--dry-run` to inspect the generated commands without training.

## Metrics

Test results include the original metrics by default. Pass
`--local_trend_metrics` to also calculate exact local-trajectory metrics:
`dtw`, `tdi`, and `pcc`. To recalculate them for an existing experiment:

```bash
python scripts/calculate_metrics.py ./exp_results/ours/<setting>
```

## White-Noise Bandwidth Cache

BB2 supports two bandwidth modes:

- `fixed`: use the value supplied by `--loss_h`
- `wn`: use the dataset-specific list stored in
  `cache/sobolev_h/best_h_cache.json`

The cache uses the dataset filename as its key:

```json
{
  "ETTh1.csv": [1.2, 1.7]
}
```

When `--h_mode wn` is selected, an existing cache entry is loaded directly. If
the dataset is missing during training, the project searches for the bandwidth
from the normalized training data and writes the resulting list to the cache.

## Results

Each completed experiment is written under the directory passed through
`--results`. Depending on the selected output options, an experiment directory
can contain:

```text
metrics.yaml
input.npy
pred.npy
true.npy
```

`result/combined_results.csv` contains the results and selected parameters used
to generate the included BB2 scripts. Its columns and experimental settings are
described in `docs/combined_results_description.md`.

`result/TSFM_result.csv` reports the separate time-series foundation-model
experiments. They are based on a modified TSFM-Bench codebase that exposes the
loss configuration while retaining its native 5% fine-tuning protocol. BB2
parameters are selected with the same validation-based procedure used here.
The TSFM-Bench codebase and its dependencies are not part of this repository.

## Repository Structure

```text
run.py                               CLI entry point and experiment dispatch
exp/exp_long_term_forecasting.py     training, validation, testing, and losses
exp/exp_basic.py                     model construction and shared setup
data_provider/                       datasets, scaling, and data loaders
models/                              forecasting model implementations
layers/                              shared neural-network layers
utils/sobolev_h.py                   white-noise bandwidth search and cache
utils/metrics.py                     forecasting metrics
cache/sobolev_h/                     committed bandwidth cache
scripts/baseline/                    baseline experiment scripts
scripts/ours/                        BB2 white-noise experiment scripts
scripts/generate_ours_scripts.py     BB2 script generator
scripts/run_time_test.py             one-epoch training-time comparison tool
scripts/calculate_metrics.py          recompute standard and local metrics
result/combined_results.csv          reported results and selected parameters
result/TSFM_result.csv               TSFM-Bench 5% fine-tuning results
docs/                                result and reproducibility documentation
```

The central execution path is:

```text
run.py
  -> Exp_Long_Term_Forecast
  -> data_provider
  -> selected model in models/
  -> Sobolev loss and optional white-noise h cache
  -> validation, testing, metrics, and saved results
```

## Reproducibility Documentation

See the following files for the reported table structure and parameter
selection procedure:

- `docs/combined_results_description.md`
- `docs/reproducibility_and_parameter_selection.md`

In these documents, reproducibility refers specifically to reproducing the
results reported in `result/combined_results.csv`.

## Acknowledgements

This repository is built on top of
[Time-Series-Library (TSLib)](https://github.com/thuml/Time-Series-Library).
We thank the TSLib authors for their codebase and the preprocessed dataset
release. Copyright notices and license texts for this and other third-party
components are listed in [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
