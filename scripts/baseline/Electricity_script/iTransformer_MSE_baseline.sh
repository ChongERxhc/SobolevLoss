#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/baseline}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=iTransformer

echo "Running Electricity_96_96_iTransformer_base_pl96_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_96_iTransformer_base_pl96_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_96_iTransformer_base_pl96_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_96 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Electricity_96_192_iTransformer_base_pl192_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_192_iTransformer_base_pl192_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_192_iTransformer_base_pl192_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_192 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Electricity_96_336_iTransformer_base_pl336_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_336_iTransformer_base_pl336_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_336_iTransformer_base_pl336_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_336 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Electricity_96_720_iTransformer_base_pl720_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_720_iTransformer_base_pl720_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_720_iTransformer_base_pl720_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_720 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des MSE_baseline \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
  --sobolev_loss_mode base \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi
