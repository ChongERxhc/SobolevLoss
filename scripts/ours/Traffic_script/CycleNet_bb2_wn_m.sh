#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=CycleNet

echo "Running Traffic_96_96_seed2023_h-wn_m_a0-09_ar-01_m-2_a1-18_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-2_a1-1.8_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_96_seed2023_h-wn_m_a0-09_ar-01_m-2_a1-18_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-2_a1-1.8_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_96_seed2023_h-wn_m_a0-09_ar-01_m-2_a1-18_CycleNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-2_a1-1.8_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_96_seed2023_h-wn_m_a0-09_ar-01_m-2_a1-18 \
  --model CycleNet \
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
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
  --learning_rate 0.002 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-2_a1-1.8 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 1.8 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Traffic_96_192_seed2023_h-wn_m_a0-09_ar-01_m-025_a1-0225_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.25_a1-0.225_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_192_seed2023_h-wn_m_a0-09_ar-01_m-025_a1-0225_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.25_a1-0.225_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_192_seed2023_h-wn_m_a0-09_ar-01_m-025_a1-0225_CycleNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.25_a1-0.225_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_192_seed2023_h-wn_m_a0-09_ar-01_m-025_a1-0225 \
  --model CycleNet \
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
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
  --learning_rate 0.002 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-0.25_a1-0.225 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 0.225 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Traffic_96_336_seed2023_h-wn_m_a0-09_ar-01_m-0125_a1-01125_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_336_seed2023_h-wn_m_a0-09_ar-01_m-0125_a1-01125_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_336_seed2023_h-wn_m_a0-09_ar-01_m-0125_a1-01125_CycleNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_336_seed2023_h-wn_m_a0-09_ar-01_m-0125_a1-01125 \
  --model CycleNet \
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
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
  --learning_rate 0.002 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-0.125_a1-0.1125 \
  --sobolev_loss_mode bb2 \
  --no_save \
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

echo "Running Traffic_96_720_seed2023_h-wn_m_a0-09_ar-01_m-00625_a1-005625_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.0625_a1-0.05625_0"
if [[ -f "${RESULTS_DIR}/Traffic_96_720_seed2023_h-wn_m_a0-09_ar-01_m-00625_a1-005625_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.0625_a1-0.05625_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Traffic_96_720_seed2023_h-wn_m_a0-09_ar-01_m-00625_a1-005625_CycleNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.9_ar-0.1_m-0.0625_a1-0.05625_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_720_seed2023_h-wn_m_a0-09_ar-01_m-00625_a1-005625 \
  --model CycleNet \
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
  --model_type mlp \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
  --learning_rate 0.002 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.9_ar-0.1_m-0.0625_a1-0.05625 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.9 \
  --loss_ar 0.1 \
  --loss_a1 0.05625 \
  --loss_a2 0 \
  --h_mode wn
fi
