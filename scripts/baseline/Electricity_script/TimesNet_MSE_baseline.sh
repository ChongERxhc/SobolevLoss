#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/baseline}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=TimesNet

echo "Running Electricity_96_96_TimesNet_base_pl96_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_96_TimesNet_base_pl96_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_96_TimesNet_base_pl96_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_96 \
  --model TimesNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --d_ff 512 \
  --d_model 256 \
  --top_k 5 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Electricity_96_192_TimesNet_base_pl192_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_192_TimesNet_base_pl192_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_192_TimesNet_base_pl192_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_192 \
  --model TimesNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --d_ff 512 \
  --d_model 256 \
  --top_k 5 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Electricity_96_336_TimesNet_base_pl336_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_336_TimesNet_base_pl336_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_336_TimesNet_base_pl336_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_336 \
  --model TimesNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --d_ff 512 \
  --d_model 256 \
  --top_k 5 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Electricity_96_720_TimesNet_base_pl720_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_720_TimesNet_base_pl720_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_720_TimesNet_base_pl720_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_720 \
  --model TimesNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --d_ff 512 \
  --d_model 256 \
  --top_k 5 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi
