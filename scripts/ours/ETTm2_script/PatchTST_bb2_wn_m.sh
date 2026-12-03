#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=PatchTST

echo "Running ETTm2_96_96_h-wn_m_a0-09_ar-01_m-1_a1-09_PatchTST_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-1_a1-0.9_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_96_h-wn_m_a0-09_ar-01_m-1_a1-09_PatchTST_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-1_a1-0.9_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_96_h-wn_m_a0-09_ar-01_m-1_a1-09_PatchTST_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-1_a1-0.9_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96_h-wn_m_a0-09_ar-01_m-1_a1-09 \
  --model PatchTST \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-1_a1-0.9 \
  --itr 1 \
  --batch_size 32 \
  --n_heads 16 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 0.9 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_192_h-wn_m_a0-09_ar-01_m-0_a1-0_PatchTST_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_192_h-wn_m_a0-09_ar-01_m-0_a1-0_PatchTST_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_192_h-wn_m_a0-09_ar-01_m-0_a1-0_PatchTST_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_192_h-wn_m_a0-09_ar-01_m-0_a1-0 \
  --model PatchTST \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0 \
  --itr 1 \
  --batch_size 128 \
  --n_heads 2 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 0 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_336_h-wn_m_a0-09_ar-01_m-0_a1-0_PatchTST_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_336_h-wn_m_a0-09_ar-01_m-0_a1-0_PatchTST_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_336_h-wn_m_a0-09_ar-01_m-0_a1-0_PatchTST_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_336_h-wn_m_a0-09_ar-01_m-0_a1-0 \
  --model PatchTST \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-0_a1-0 \
  --itr 1 \
  --batch_size 32 \
  --n_heads 4 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 0 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_720_h-wn_m_a0-09_ar-01_m-0125_a1-01125_PatchTST_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_720_h-wn_m_a0-09_ar-01_m-0125_a1-01125_PatchTST_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_720_h-wn_m_a0-09_ar-01_m-0125_a1-01125_PatchTST_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_720_h-wn_m_a0-09_ar-01_m-0125_a1-01125 \
  --model PatchTST \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125 \
  --itr 1 \
  --batch_size 128 \
  --n_heads 4 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 0.1125 \
  --loss_a2 0 \
  --h_mode wn
fi
