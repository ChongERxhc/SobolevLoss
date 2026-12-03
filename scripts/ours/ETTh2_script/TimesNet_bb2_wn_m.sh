#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=TimesNet

echo "Running ETTh2_96_96_h-wn_m_a0-06_ar-04_m-0125_a1-0075_TimesNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0"
if [[ -f "${RESULTS_DIR}/ETTh2_96_96_h-wn_m_a0-06_ar-04_m-0125_a1-0075_TimesNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh2_96_96_h-wn_m_a0-06_ar-04_m-0125_a1-0075_TimesNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_96_h-wn_m_a0-06_ar-04_m-0125_a1-0075 \
  --model TimesNet \
  --data ETTh2 \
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
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075 \
  --itr 1 \
  --d_ff 32 \
  --d_model 32 \
  --top_k 5 \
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
  --loss_a1 0.075 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh2_96_192_h-wn_m_a0-06_ar-04_m-025_a1-015_TimesNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0"
if [[ -f "${RESULTS_DIR}/ETTh2_96_192_h-wn_m_a0-06_ar-04_m-025_a1-015_TimesNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh2_96_192_h-wn_m_a0-06_ar-04_m-025_a1-015_TimesNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_192_h-wn_m_a0-06_ar-04_m-025_a1-015 \
  --model TimesNet \
  --data ETTh2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15 \
  --itr 1 \
  --d_ff 32 \
  --d_model 32 \
  --top_k 5 \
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
  --loss_a1 0.15 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh2_96_336_h-wn_m_a0-06_ar-04_m-05_a1-03_TimesNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3_0"
if [[ -f "${RESULTS_DIR}/ETTh2_96_336_h-wn_m_a0-06_ar-04_m-05_a1-03_TimesNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh2_96_336_h-wn_m_a0-06_ar-04_m-05_a1-03_TimesNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_336_h-wn_m_a0-06_ar-04_m-05_a1-03 \
  --model TimesNet \
  --data ETTh2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3 \
  --itr 1 \
  --d_ff 32 \
  --d_model 32 \
  --top_k 5 \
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
  --loss_a1 0.3 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh2_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12_TimesNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
if [[ -f "${RESULTS_DIR}/ETTh2_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12_TimesNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh2_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12_TimesNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_720_h-wn_m_a0-06_ar-04_m-2_a1-12 \
  --model TimesNet \
  --data ETTh2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2 \
  --itr 1 \
  --d_ff 32 \
  --d_model 32 \
  --top_k 5 \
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
