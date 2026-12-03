#!/bin/bash
set -euo pipefail

GPU="${1:-0}"
RESULTS_DIR="${RESULTS_DIR:-./exp_results/ours}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${RESULTS_DIR}"

model_name=iTransformer

echo "Running Electricity_96_96_h-wn_m_a0-08_ar-02_m-025_a1-02_iTransformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_96_h-wn_m_a0-08_ar-02_m-025_a1-02_iTransformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_96_h-wn_m_a0-08_ar-02_m-025_a1-02_iTransformer_bb2_pl96_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_96_h-wn_m_a0-08_ar-02_m-025_a1-02 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2 \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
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
  --loss_a1 0.2 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Electricity_96_192_h-wn_m_a0-08_ar-02_m-025_a1-02_iTransformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_192_h-wn_m_a0-08_ar-02_m-025_a1-02_iTransformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_192_h-wn_m_a0-08_ar-02_m-025_a1-02_iTransformer_bb2_pl192_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_192_h-wn_m_a0-08_ar-02_m-025_a1-02 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.25_a1-0.2 \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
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
  --loss_a1 0.2 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Electricity_96_336_h-wn_m_a0-08_ar-02_m-0125_a1-01_iTransformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_336_h-wn_m_a0-08_ar-02_m-0125_a1-01_iTransformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_336_h-wn_m_a0-08_ar-02_m-0125_a1-01_iTransformer_bb2_pl336_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_336_h-wn_m_a0-08_ar-02_m-0125_a1-01 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0.125_a1-0.1 \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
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
  --loss_a1 0.1 \
  --loss_a2 0 \
  --h_mode wn
fi

echo "Running Electricity_96_720_h-wn_m_a0-08_ar-02_m-0_a1-0_iTransformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0_a1-0_0"
if [[ -f "${RESULTS_DIR}/Electricity_96_720_h-wn_m_a0-08_ar-02_m-0_a1-0_iTransformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0_a1-0_0/metrics.yaml" && "${RERUN:-0}" != "1" ]]; then
  echo "Skip existing Electricity_96_720_h-wn_m_a0-08_ar-02_m-0_a1-0_iTransformer_bb2_pl720_long_term_forecast_bb2_wn_m_a0-0.8_ar-0.2_m-0_a1-0_0"
else
"${PYTHON_BIN}" -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_720_h-wn_m_a0-08_ar-02_m-0_a1-0 \
  --model iTransformer \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 3 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des bb2_wn_m_a0-0.8_ar-0.2_m-0_a1-0 \
  --itr 1 \
  --batch_size 16 \
  --d_ff 512 \
  --d_model 512 \
  --learning_rate 0.0005 \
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
  --loss_a1 0 \
  --loss_a2 0 \
  --h_mode wn
fi
