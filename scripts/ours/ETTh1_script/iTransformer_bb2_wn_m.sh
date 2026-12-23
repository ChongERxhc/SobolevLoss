#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=iTransformer

echo "Running ETTh1_96_96_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_96_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_96_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96_h-wn_m_a0-095_ar-005_m-00625_a1-0059375 \
  --model iTransformer \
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
  --des bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375 \
  --itr 1 \
  --d_ff 128 \
  --d_model 128 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.95 \
  --loss_ar 0.05 \
  --loss_a1 0.059375 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh1_96_192_h-wn_m_a0-095_ar-005_m-0125_a1-011875_iTransformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.125_a1-0.11875_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_192_h-wn_m_a0-095_ar-005_m-0125_a1-011875_iTransformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.125_a1-0.11875_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_192_h-wn_m_a0-095_ar-005_m-0125_a1-011875_iTransformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.125_a1-0.11875_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_192_h-wn_m_a0-095_ar-005_m-0125_a1-011875 \
  --model iTransformer \
  --data ETTh1 \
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
  --des bb2_wn_m_a0-0.95_ar-0.05_m-0.125_a1-0.11875 \
  --itr 1 \
  --d_ff 128 \
  --d_model 128 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.95 \
  --loss_ar 0.05 \
  --loss_a1 0.11875 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh1_96_336_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_336_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_336_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_336_h-wn_m_a0-095_ar-005_m-00625_a1-0059375 \
  --model iTransformer \
  --data ETTh1 \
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
  --des bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375 \
  --itr 1 \
  --d_ff 128 \
  --d_model 128 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.95 \
  --loss_ar 0.05 \
  --loss_a1 0.059375 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh1_96_720_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_720_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_720_h-wn_m_a0-095_ar-005_m-00625_a1-0059375_iTransformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_720_h-wn_m_a0-095_ar-005_m-00625_a1-0059375 \
  --model iTransformer \
  --data ETTh1 \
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
  --des bb2_wn_m_a0-0.95_ar-0.05_m-0.0625_a1-0.059375 \
  --itr 1 \
  --d_ff 128 \
  --d_model 128 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.95 \
  --loss_ar 0.05 \
  --loss_a1 0.059375 \
  --loss_a2 0 \
  --h_mode wn
fi
