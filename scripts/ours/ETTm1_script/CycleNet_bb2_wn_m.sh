#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=CycleNet

echo "Running ETTm1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0"
if [[ -f "${RESULTS_DIR}/ETTm1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16 \
  --model CycleNet \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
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
  --des bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 1.6 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0"
if [[ -f "${RESULTS_DIR}/ETTm1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04 \
  --model CycleNet \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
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
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 0.4 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0"
if [[ -f "${RESULTS_DIR}/ETTm1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-05_a1-04 \
  --model CycleNet \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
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
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 0.4 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTm1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
if [[ -f "${RESULTS_DIR}/ETTm1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTm1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08 \
  --model CycleNet \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --cycle 96 \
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
  --des bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 0.8 \
  --loss_a2 0 \
  --h_mode wn
fi
