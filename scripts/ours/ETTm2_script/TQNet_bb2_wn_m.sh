#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=TQNet

echo "Running ETTm2_96_96_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_96_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_96_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24 \
  --model TQNet \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 2.4 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_192_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_192_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_192_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_192_seed2023_h-wn_m_a0-06_ar-04_m-4_a1-24 \
  --model TQNet \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-4_a1-2.4 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 2.4 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm2_96_336_seed2023_h-wn_m_a0-06_ar-04_m-05_a1-03_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_336_seed2023_h-wn_m_a0-06_ar-04_m-05_a1-03_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_336_seed2023_h-wn_m_a0-06_ar-04_m-05_a1-03_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_336_seed2023_h-wn_m_a0-06_ar-04_m-05_a1-03 \
  --model TQNet \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.5_a1-0.3 \
  --sobolev_loss_mode bb2 \
  --no_save \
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

echo "Running ETTm2_96_720_seed2023_h-wn_m_a0-06_ar-04_m-1_a1-06_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-1_a1-0.6_0"
if [[ -f "${RESULTS_DIR}/ETTm2_96_720_seed2023_h-wn_m_a0-06_ar-04_m-1_a1-06_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-1_a1-0.6_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm2_96_720_seed2023_h-wn_m_a0-06_ar-04_m-1_a1-06_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-1_a1-0.6_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_720_seed2023_h-wn_m_a0-06_ar-04_m-1_a1-06 \
  --model TQNet \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-1_a1-0.6 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 0.6 \
  --loss_a2 0 \
  --h_mode wn
fi
