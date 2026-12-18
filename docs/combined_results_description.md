# Description of `combined_results.csv`

`combined_results.csv` is the consolidated results table under the core evaluation setting. It compares the test-set performance of the baseline, BB1, BB2, DBLoss, DTSN, and TILDEQ settings for long-term forecasting. The table contains 196 rows, covering:

- 7 datasets: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `Electricity`, `Traffic`, and `Weather`
- 7 models: `Autoformer`, `DLinear`, `PatchTST`, `TimesNet`, `iTransformer`, `TQNet`, and `CycleNet`
- 4 prediction lengths: `96`, `192`, `336`, and `720`

Each row represents one `(Dataset, Model, PredLen)` experiment. All MSE and MAE values are test-set metrics, where lower values indicate better performance.

Here, reproducibility refers specifically to reproducing the results reported in `combined_results.csv`.

## Column Descriptions

| Column | Description |
|---|---|
| `Dataset` | Dataset name. |
| `Model` | Forecasting model name. |
| `PredLen` | Prediction length. The input sequence length is fixed at 96. |
| `BaselineMSE` | Test-set MSE under the baseline setting. |
| `BaselineMAE` | Test-set MAE under the baseline setting. |
| `BB1_TestMSE` | Test-set MSE under the BB1 setting (original forecasting loss with first-order derivative supervision). |
| `BB1_TestMAE` | Test-set MAE under the BB1 setting (original forecasting loss with first-order derivative supervision). |
| `BB1_A1` | The `a1` parameter selected for BB1. |
| `DBLoss_TestMSE` | Test-set MSE under the DBLoss setting. |
| `DBLoss_TestMAE` | Test-set MAE under the DBLoss setting. |
| `DBLoss_Beta` | The `beta` parameter selected for DBLoss. |
| `BB2_M0_TestMSE` | Test-set MSE for the BB2 setting with `m=0` (reconstruction-based supervision without the first-order derivative term). |
| `BB2_M0_TestMAE` | Test-set MAE for the BB2 setting with `m=0` (reconstruction-based supervision without the first-order derivative term). |
| `BB2_BestM_TestMSE` | Test-set MSE for the proposed BB2 setting with the validation-selected `m`. |
| `BB2_BestM_TestMAE` | Test-set MAE for the proposed BB2 setting with the validation-selected `m`. |
| `BB2_A0` | The `a0` parameter selected for BB2. It is fixed for the same `(Dataset, Model)` pair across all prediction lengths. |
| `BB2_M` | The `m` parameter selected for BB2. The actual first-order coefficient is `a1 = a0 * m`. |
| `DTSN_TestMSE` | Test-set MSE under the DTSN objective. |
| `DTSN_TestMAE` | Test-set MAE under the DTSN objective. |
| `TILDEQ_TestMSE` | Test-set MSE reported by the original TILDE-Q work, when available. |
| `TILDEQ_TestMAE` | Test-set MAE reported by the original TILDE-Q work, when available. |

All trainable-loss parameters reported by this repository are selected based on validation-set MSE. TILDEQ values are directly transcribed from the original work and therefore have no local parameter-selection run.

For details on parameter selection and experimental reproducibility, see `reproducibility_and_parameter_selection.md`.

## Experimental Settings

### 1. Baseline

The baseline uses the original model training setup without Sobolev or decomposition-based auxiliary terms. Its training objective is the standard forecasting loss. The corresponding columns in the core results table are `BaselineMSE` and `BaselineMAE`.

### 2. Ours: BB2 with Selected `m`

BB2 with selected `m` is the proposed setting reported in the `BB2_BestM_*` columns. It uses a white-noise-selected smoothing bandwidth to decompose each sequence into a low-frequency component and residual, then combines their losses with an optional first-order term:

```text
L_BB2 = a0 * loss_zero + scaled(ar) * loss_res + scaled(a0 * m) * loss_one
```

where `ar = 1 - a0` and `a1 = a0 * m`. The selected `a0` is shared by the four prediction lengths of a dataset-model pair, while `m` is selected independently for each prediction length. This is the setting used to generate the scripts under `scripts/ours/`.

### 3. BB1

BB1 is the original forecasting loss with first-order derivative supervision. In addition to the original forecasting error, it introduces a first-derivative or velocity term so that the predicted sequence matches the target sequence in both value and local variation.

The BB1 training loss contains:

- The original forecasting loss, `loss_org`
- The first-derivative loss, `loss_one`
- A first-order weight controlled by `a1`, with dynamic scaling based on `loss_org / loss_one`

It can be summarized as:

```text
L_BB1 = loss_org + scaled(a1) * loss_one
```

Here, `scaled(a1)` denotes the dynamic scaling used in the implementation.

### 4. DBLoss

DBLoss is a decomposition-based loss. It first uses an exponential moving average (EMA) to decompose the predicted and target sequences into trend and seasonal/residual components, and then computes separate losses for them:

- MSE for the seasonal/residual component
- MAE for the trend component
- Scale alignment of the trend loss based on the ratio between the residual loss and trend loss

The implementation is:

```text
season_loss = MSE(pred_season, true_season)
trend_loss  = MAE(pred_trend, true_trend)
trend_loss  = trend_loss * stop_grad(season_loss / trend_loss)
L_DBLoss    = beta * season_loss + (1 - beta) * trend_loss
```

The EMA decomposition coefficient `alpha` is fixed at `0.2`.

For dataset-model settings that overlap with the dbdos source code, we reuse the parameter values supplied by that implementation. For settings without an overlap, we enumerate the DBLoss parameter search space and select the validation-MSE-best value; the resulting choice is recorded in `DBLoss_Beta`.

### 5. BB2 with `m=0`

BB2 is the Reconstruction-Based Sobolev Supervision loss. It uses a white-noise or smoothing kernel to decompose each sequence into a low-frequency trend component and a residual component, and then computes:

- `loss_zero`: trend-component loss
- `loss_res`: residual-component loss
- `loss_one`: optional first-derivative or velocity loss

The general BB2 loss is:

```text
L_BB2 = a0 * loss_zero + scaled(ar) * loss_res + scaled(a1) * loss_one
```

where `ar = 1 - a0`. Under the `m=0` setting, `a1=0`, so the first-order term is excluded and only the trend and residual terms are used:

```text
L_BB2_m0 = a0 * loss_zero + scaled(ar) * loss_res
```

`BB2_M0_TestMSE` and `BB2_M0_TestMAE` report the corresponding test-set results.

### 6. DTSN

DTSN results in this table are our reproduction results. The original paper defines its loss for single-step forecasting and does not support multi-step forecasting directly, so we reimplement the loss for the multi-step setting used in this repository. Its objective combines the forecasting MSE with an MSE on first differences:

```text
L_DTSN = MSE(pred, true) + MSE(diff(pred), diff(true))
```

`DTSN_TestMSE` and `DTSN_TestMAE` report these reimplemented multi-step test metrics. DTSN is included as an additional comparison; it is not expected to outperform the baseline on every setting.

### 7. TILDEQ

TILDEQ results are transcribed directly from the original TILDE-Q work rather than reproduced in this repository. They are included only where the original paper reports a matching setting: the five original models on `ETTm1`, `Electricity`, `Traffic`, and `Weather` (80 rows). Empty TILDEQ cells indicate that no directly comparable original-paper result is available.
