#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=TQNet

echo "Running ETTh1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-025_a1-02_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-025_a1-02_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-025_a1-02_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96_seed2023_h-wn_m_a0-08_ar-02_m-025_a1-02 \
  --model TQNet \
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
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 0.2 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01 \
  --model TQNet \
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
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 0.1 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running ETTh1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_336_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08 \
  --model TQNet \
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
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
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

echo "Running ETTh1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
if [[ -f "${RESULTS_DIR}/ETTh1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing ETTh1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08 \
  --model TQNet \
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
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 256 \
  --learning_rate 0.001 \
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
