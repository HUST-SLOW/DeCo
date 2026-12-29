#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Batch mode: --all [mvtec|visa|all] [--dry_run].
if [[ "${1:-}" == "--all" ]]; then
  exec python utils/prepare_masks.py --all "${@:2}"
elif (( $# )); then
  echo "Usage: bash scripts/prepare_masks.sh [--all [mvtec|visa|all] [--dry_run]]" >&2
  exit 2
fi

# Enable exactly one complete dataset section below.
# To switch, comment the active section and uncomment the desired section.
# With raw normal images, run scripts/extract_foregrounds.sh for the target first.

# === DATASET: mvtec ===
# Edit this explicit source -> target task and its three input directories.
SOURCE_DATASET="mvtec"
SOURCE_PRODUCT="cable"
TARGET_DATASET="mvtec"
TARGET_PRODUCT="bottle"
TARGET_DATA_DIR="data/mvtec_anomaly_detection/${TARGET_PRODUCT}/train/good"
FOREGROUND_DIR="data/foreground/${TARGET_DATASET}/${TARGET_PRODUCT}"
SOURCE_MASK_DIR="data/mvtec_anomaly_detection/${SOURCE_PRODUCT}/ground_truth"
OUTPUT_DIR="outputs/prepared_masks/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}/${SOURCE_PRODUCT}"
LOG_DIR="outputs/logs/prepare_masks/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}"
mkdir -p "$LOG_DIR"

python utils/prepare_masks.py \
  --source_dataset="$SOURCE_DATASET" \
  --source_product="$SOURCE_PRODUCT" \
  --target_dataset="$TARGET_DATASET" \
  --target_product="$TARGET_PRODUCT" \
  --target_data_dir="$TARGET_DATA_DIR" \
  --foreground_dir="$FOREGROUND_DIR" \
  --source_mask_dir="$SOURCE_MASK_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --resolution=1024 \
  --seed=42 \
  > "${LOG_DIR}/${SOURCE_PRODUCT}.log" 2>&1

# === DATASET: visa (disabled) ===
# # Edit this explicit source -> target task and its three input directories.
# SOURCE_DATASET="mvtec"
# SOURCE_PRODUCT="cable"
# TARGET_DATASET="visa"
# TARGET_PRODUCT="candle"
# TARGET_DATA_DIR="data/visa/${TARGET_PRODUCT}/train/good"
# FOREGROUND_DIR="data/foreground/${TARGET_DATASET}/${TARGET_PRODUCT}"
# SOURCE_MASK_DIR="data/mvtec_anomaly_detection/${SOURCE_PRODUCT}/ground_truth"
# OUTPUT_DIR="outputs/prepared_masks/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}/${SOURCE_PRODUCT}"
# LOG_DIR="outputs/logs/prepare_masks/${TARGET_DATASET}/${TARGET_PRODUCT}/${SOURCE_DATASET}"
# mkdir -p "$LOG_DIR"
#
# python utils/prepare_masks.py \
#   --source_dataset="$SOURCE_DATASET" \
#   --source_product="$SOURCE_PRODUCT" \
#   --target_dataset="$TARGET_DATASET" \
#   --target_product="$TARGET_PRODUCT" \
#   --target_data_dir="$TARGET_DATA_DIR" \
#   --foreground_dir="$FOREGROUND_DIR" \
#   --source_mask_dir="$SOURCE_MASK_DIR" \
#   --output_dir="$OUTPUT_DIR" \
#   --resolution=1024 \
#   --seed=42 \
#   > "${LOG_DIR}/${SOURCE_PRODUCT}.log" 2>&1
#
