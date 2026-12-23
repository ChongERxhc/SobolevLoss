#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=TQNet

echo "Running Traffic_96_96_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_96_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_96_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.125_a1-0.075_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_96_seed2023_h-wn_m_a0-06_ar-04_m-0125_a1-0075 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --cycle 168 \
  --use_revin 1 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 16 \
  --learning_rate 0.003 \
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

echo "Running Traffic_96_192_seed2023_h-wn_m_a0-06_ar-04_m-00625_a1-00375_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.0625_a1-0.0375_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_192_seed2023_h-wn_m_a0-06_ar-04_m-00625_a1-00375_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.0625_a1-0.0375_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_192_seed2023_h-wn_m_a0-06_ar-04_m-00625_a1-00375_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0.0625_a1-0.0375_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_192_seed2023_h-wn_m_a0-06_ar-04_m-00625_a1-00375 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --cycle 168 \
  --use_revin 1 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 16 \
  --learning_rate 0.003 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0.0625_a1-0.0375 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 0.0375 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Traffic_96_336_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_336_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_336_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_336_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --cycle 168 \
  --use_revin 1 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 16 \
  --learning_rate 0.003 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 0 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Traffic_96_720_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_720_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_720_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_720_seed2023_h-wn_m_a0-06_ar-04_m-0_a1-0 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --cycle 168 \
  --use_revin 1 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 16 \
  --learning_rate 0.003 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.6_ar-0.4_m-0_a1-0 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.6 \
  --loss_ar 0.4 \
  --loss_a1 0 \
  --loss_a2 0 \
  --h_mode wn
fi
