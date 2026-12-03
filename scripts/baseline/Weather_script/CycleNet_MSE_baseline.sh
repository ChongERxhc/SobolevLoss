#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/baseline}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=CycleNet

echo "Running Weather_96_96_seed2023_CycleNet_base_pl96_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Weather_96_96_seed2023_CycleNet_base_pl96_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_96_seed2023_CycleNet_base_pl96_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_96_seed2023 \
  --model CycleNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.005 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des MSE_baseline \
  --sobolev_loss_mode base \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Weather_96_192_seed2023_CycleNet_base_pl192_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Weather_96_192_seed2023_CycleNet_base_pl192_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_192_seed2023_CycleNet_base_pl192_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_192_seed2023 \
  --model CycleNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.005 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des MSE_baseline \
  --sobolev_loss_mode base \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Weather_96_336_seed2023_CycleNet_base_pl336_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Weather_96_336_seed2023_CycleNet_base_pl336_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_336_seed2023_CycleNet_base_pl336_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_336_seed2023 \
  --model CycleNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.005 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des MSE_baseline \
  --sobolev_loss_mode base \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi

echo "Running Weather_96_720_seed2023_CycleNet_base_pl720_long_term_forecast_MSE_baseline_0"
if [[ -f "${RESULTS_DIR}/Weather_96_720_seed2023_CycleNet_base_pl720_long_term_forecast_MSE_baseline_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_720_seed2023_CycleNet_base_pl720_long_term_forecast_MSE_baseline_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_720_seed2023 \
  --model CycleNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.005 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des MSE_baseline \
  --sobolev_loss_mode base \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}"
fi
