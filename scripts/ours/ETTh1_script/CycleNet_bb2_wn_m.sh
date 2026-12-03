#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=CycleNet

echo "Running ETTh1_96_96_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_96_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_96_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015 \
  --model CycleNet \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 24 \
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
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15 \
  --sobolev_loss_mode bb2 \
  --no_save \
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

echo "Running ETTh1_96_192_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_192_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_192_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_192_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075 \
  --model CycleNet \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 24 \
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
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075 \
  --sobolev_loss_mode bb2 \
  --no_save \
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

echo "Running ETTh1_96_336_seed2023_h-wn_m_a0-06_ar-04_m-2_a1-12_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_336_seed2023_h-wn_m_a0-06_ar-04_m-2_a1-12_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_336_seed2023_h-wn_m_a0-06_ar-04_m-2_a1-12_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_336_seed2023_h-wn_m_a0-06_ar-04_m-2_a1-12 \
  --model CycleNet \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 24 \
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
  --des bb2_wn_m_a0-0.6_ar-0.4_m-2_a1-1.2 \
  --sobolev_loss_mode bb2 \
  --no_save \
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

echo "Running ETTh1_96_720_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_720_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_720_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_720_seed2023_h-wn_m_a0-06_ar-04_m-025_a1-015 \
  --model CycleNet \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 24 \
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
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.25_a1-0.15 \
  --sobolev_loss_mode bb2 \
  --no_save \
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
