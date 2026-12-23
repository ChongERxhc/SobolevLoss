#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=Autoformer

echo "Running ETTm2_96_96_h-wn_m_a0-02_ar-08_m-2_a1-04_Autoformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-2_a1-0.4_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_96_h-wn_m_a0-02_ar-08_m-2_a1-04_Autoformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-2_a1-0.4_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_96_h-wn_m_a0-02_ar-08_m-2_a1-04_Autoformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-2_a1-0.4_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96_h-wn_m_a0-02_ar-08_m-2_a1-04 \
  --model Autoformer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 1 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.2_ar-0.8_m-2_a1-0.4 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.2 \
  --loss_ar 0.8 \
  --loss_a1 0.4 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_192_h-wn_m_a0-02_ar-08_m-05_a1-01_Autoformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0.5_a1-0.1_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_192_h-wn_m_a0-02_ar-08_m-05_a1-01_Autoformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0.5_a1-0.1_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_192_h-wn_m_a0-02_ar-08_m-05_a1-01_Autoformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0.5_a1-0.1_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_192_h-wn_m_a0-02_ar-08_m-05_a1-01 \
  --model Autoformer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 1 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.2_ar-0.8_m-0.5_a1-0.1 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.2 \
  --loss_ar 0.8 \
  --loss_a1 0.1 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_336_h-wn_m_a0-02_ar-08_m-025_a1-005_Autoformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0.25_a1-0.05_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_336_h-wn_m_a0-02_ar-08_m-025_a1-005_Autoformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0.25_a1-0.05_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_336_h-wn_m_a0-02_ar-08_m-025_a1-005_Autoformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0.25_a1-0.05_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_336_h-wn_m_a0-02_ar-08_m-025_a1-005 \
  --model Autoformer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 1 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.2_ar-0.8_m-0.25_a1-0.05 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.2 \
  --loss_ar 0.8 \
  --loss_a1 0.05 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_720_h-wn_m_a0-02_ar-08_m-0_a1-0_Autoformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0_a1-0_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_720_h-wn_m_a0-02_ar-08_m-0_a1-0_Autoformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0_a1-0_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_720_h-wn_m_a0-02_ar-08_m-0_a1-0_Autoformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.2_ar-0.8_m-0_a1-0_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_720_h-wn_m_a0-02_ar-08_m-0_a1-0 \
  --model Autoformer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 1 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.2_ar-0.8_m-0_a1-0 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.2 \
  --loss_ar 0.8 \
  --loss_a1 0 \
  --loss_a2 0 \
  --h_mode wn
fi
