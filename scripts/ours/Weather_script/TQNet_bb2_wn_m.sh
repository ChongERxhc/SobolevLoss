#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=TQNet

echo "Running Weather_96_96_seed2023_h-wn_m_a0-08_ar-02_m-00625_a1-005_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.0625_a1-0.05_0"
if [[ -f "${RESULTS_DIR}/Weather_96_96_seed2023_h-wn_m_a0-08_ar-02_m-00625_a1-005_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.0625_a1-0.05_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_96_seed2023_h-wn_m_a0-08_ar-02_m-00625_a1-005_TQNet_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.0625_a1-0.05_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_96_seed2023_h-wn_m_a0-08_ar-02_m-00625_a1-005 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
  --learning_rate 0.001 \
  --lradj tq_type3 \
  --pct_start 0.3 \
  --random_seed 2023 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.0625_a1-0.05 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 0.05 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Weather_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0"
if [[ -f "${RESULTS_DIR}/Weather_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01_TQNet_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_192_seed2023_h-wn_m_a0-08_ar-02_m-0125_a1-01 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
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

echo "Running Weather_96_336_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0"
if [[ -f "${RESULTS_DIR}/Weather_96_336_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_336_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16_TQNet_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_336_seed2023_h-wn_m_a0-08_ar-02_m-2_a1-16 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
  --learning_rate 0.001 \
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

echo "Running Weather_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
if [[ -f "${RESULTS_DIR}/Weather_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Weather_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08_TQNet_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-1_a1-0.8_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id Weather_96_720_seed2023_h-wn_m_a0-08_ar-02_m-1_a1-08 \
  --model TQNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --cycle 144 \
  --use_revin 1 \
  --dropout 0.5 \
  --train_epochs 30 \
  --patience 5 \
  --itr 1 \
  --batch_size 64 \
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
