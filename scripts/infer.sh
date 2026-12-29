#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Enable exactly one complete dataset section below.
# To switch, comment the active section and uncomment the desired section.

# === DATASET: mvtec ===
# Edit the GPU and task settings below before running this experiment.
export CUDA_VISIBLE_DEVICES=0

# One complete source -> target task; all prepared pairs are generated once.
# Use --total_infer_num in the command below if a different total is required.
SOURCE_DATASET="mvtec"
SOURCE_PRODUCT="cable"
TARGET_DATASET="mvtec"
TARGET_PRODUCT="bottle"
PRODUCT_LORA_PATH="outputs/checkpoints/${TARGET_DATASET}/${TARGET_PRODUCT}/product-checkpoint"
ANOMALY_LORA_PATH="outputs/checkpoints/${SOURCE_DATASET}/${SOURCE_PRODUCT}/anomaly-checkpoint"
REF_DATA_DIR="outputs/prepared_masks/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}/${SOURCE_PRODUCT}"
OUTPUT_DIR="outputs/images/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}/${SOURCE_PRODUCT}"
LOG_DIR="outputs/logs/infer/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}"
mkdir -p "$LOG_DIR"

python examples/DeCo_infer.py \
  --config=configs/deco.yaml \
  --source_dataset="$SOURCE_DATASET" \
  --source_product="$SOURCE_PRODUCT" \
  --target_dataset="$TARGET_DATASET" \
  --target_product="$TARGET_PRODUCT" \
  --product_lora_path="$PRODUCT_LORA_PATH" \
  --anomaly_lora_path="$ANOMALY_LORA_PATH" \
  --ref_data_dir="$REF_DATA_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --seed_start=0 \
  > "${LOG_DIR}/${SOURCE_PRODUCT}.log" 2>&1

# === DATASET: visa (disabled) ===
# # Edit the GPU and task settings below before running this experiment.
# export CUDA_VISIBLE_DEVICES=0
#
# # One complete source -> target task; all prepared pairs are generated once.
# # Use --total_infer_num in the command below if a different total is required.
# SOURCE_DATASET="mvtec"
# SOURCE_PRODUCT="cable"
# TARGET_DATASET="visa"
# TARGET_PRODUCT="candle"
# PRODUCT_LORA_PATH="outputs/checkpoints/${TARGET_DATASET}/${TARGET_PRODUCT}/product-checkpoint"
# ANOMALY_LORA_PATH="outputs/checkpoints/${SOURCE_DATASET}/${SOURCE_PRODUCT}/anomaly-checkpoint"
# REF_DATA_DIR="outputs/prepared_masks/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}/${SOURCE_PRODUCT}"
# OUTPUT_DIR="outputs/images/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}/${SOURCE_PRODUCT}"
# LOG_DIR="outputs/logs/infer/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}"
# mkdir -p "$LOG_DIR"
#
# python examples/DeCo_infer.py \
#   --config=configs/deco.yaml \
#   --source_dataset="$SOURCE_DATASET" \
#   --source_product="$SOURCE_PRODUCT" \
#   --target_dataset="$TARGET_DATASET" \
#   --target_product="$TARGET_PRODUCT" \
#   --product_lora_path="$PRODUCT_LORA_PATH" \
#   --anomaly_lora_path="$ANOMALY_LORA_PATH" \
#   --ref_data_dir="$REF_DATA_DIR" \
#   --output_dir="$OUTPUT_DIR" \
#   --seed_start=0 \
#   > "${LOG_DIR}/${SOURCE_PRODUCT}.log" 2>&1
#
