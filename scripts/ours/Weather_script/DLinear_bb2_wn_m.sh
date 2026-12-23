#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=DLinear

echo "Running Weather_96_96_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
if [[ -f "${RESULTS_DIR}/Weather_96_96_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_96_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_96_h-wn_m_a0-06_ar-04_m-2_a1-12 \
  --model DLinear \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 1.2 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Weather_96_192_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
if [[ -f "${RESULTS_DIR}/Weather_96_192_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_192_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_192_h-wn_m_a0-06_ar-04_m-2_a1-12 \
  --model DLinear \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 1.2 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Weather_96_336_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
if [[ -f "${RESULTS_DIR}/Weather_96_336_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_336_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_336_h-wn_m_a0-06_ar-04_m-2_a1-12 \
  --model DLinear \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 1.2 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Weather_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
if [[ -f "${RESULTS_DIR}/Weather_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12_DLinear_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12 \
  --model DLinear \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 1.2 \
  --loss_a2 0 \
  --h_mode wn
fi
