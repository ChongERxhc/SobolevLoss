#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=Autoformer

echo "Running Electricity_96_96_h-wn_m_a0-08_ar-02_m-4_a1-32_Autoformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_96_h-wn_m_a0-08_ar-02_m-4_a1-32_Autoformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_96_h-wn_m_a0-08_ar-02_m-4_a1-32_Autoformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_96_h-wn_m_a0-08_ar-02_m-4_a1-32 \
  --model Autoformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 3.2 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Electricity_96_192_h-wn_m_a0-08_ar-02_m-2_a1-16_Autoformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_192_h-wn_m_a0-08_ar-02_m-2_a1-16_Autoformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_192_h-wn_m_a0-08_ar-02_m-2_a1-16_Autoformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_192_h-wn_m_a0-08_ar-02_m-2_a1-16 \
  --model Autoformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-2_a1-1.6 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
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

echo "Running Electricity_96_336_h-wn_m_a0-08_ar-02_m-05_a1-04_Autoformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_336_h-wn_m_a0-08_ar-02_m-05_a1-04_Autoformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_336_h-wn_m_a0-08_ar-02_m-05_a1-04_Autoformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_336_h-wn_m_a0-08_ar-02_m-05_a1-04 \
  --model Autoformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.5_a1-0.4 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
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

echo "Running Electricity_96_720_h-wn_m_a0-08_ar-02_m-4_a1-32_Autoformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_720_h-wn_m_a0-08_ar-02_m-4_a1-32_Autoformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_720_h-wn_m_a0-08_ar-02_m-4_a1-32_Autoformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_720_h-wn_m_a0-08_ar-02_m-4_a1-32 \
  --model Autoformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-4_a1-3.2 \
  --itr 1 \
  --sobolev_loss_mode bb2 \
  --no_save \
  --fix_seed 2023 \
  --output_pred \
  --results "${RESULTS_DIR}" \
  --checkpoints "${CHECKPOINTS_DIR}" \
  --gpu "${GPU}" \
  --num_workers 0 \
  --loss_a0 0.8 \
  --loss_ar 0.2 \
  --loss_a1 3.2 \
  --loss_a2 0 \
  --h_mode wn
fi
