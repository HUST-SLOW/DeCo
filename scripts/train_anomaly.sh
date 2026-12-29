#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# A-LoRA is trained from MVTec source products.

# === DATASET: mvtec ===
# Edit the GPU and task settings below before running this experiment.
export CUDA_VISIBLE_DEVICES=0
export ACCELERATE_FORCE_NUM_PROCESSES=1

DATASET="mvtec"
DATA_ROOT="data/mvtec_anomaly_detection"
CHECKPOINT_ROOT="outputs/checkpoints"
LOG_DIR="outputs/logs/train_anomaly/${DATASET}"
STEPS_PER_ANOMALY=400
mkdir -p "$LOG_DIR"

# Reference-product anomaly counts; keep aligned with configs/prompts/mvtec.json.
# Remove entries here to train a subset of reference products.
declare -A subclasses_nums=(
  [bottle]=3 [cable]=8 [capsule]=5 [carpet]=5
  [grid]=5 [hazelnut]=4 [leather]=5 [metal_nut]=4
  [pill]=7 [screw]=5 [tile]=5 [toothbrush]=1
  [transistor]=4 [wood]=5 [zipper]=7
)

for product in $(printf '%s\n' "${!subclasses_nums[@]}" | sort); do
  INSTANCE_DIR="${DATA_ROOT}/${product}/test"
  MASK_DIR="${DATA_ROOT}/${product}/ground_truth"
  PRODUCT_LORA_PATH="${CHECKPOINT_ROOT}/${DATASET}/${product}/product-checkpoint"
  OUTPUT_DIR="${CHECKPOINT_ROOT}/${DATASET}/${product}/anomaly-checkpoint"
  train_steps=$(( subclasses_nums[$product] * STEPS_PER_ANOMALY ))
  printf '[train_anomaly] %s/%s: %s steps\n' "$DATASET" "$product" "$train_steps"

  accelerate launch --config_file configs/accelerater_config.yaml examples/DeCo_anomaly_main.py \
    --config=configs/deco.yaml \
    --dataset="$DATASET" \
    --product="$product" \
    --instance_data_dir="$INSTANCE_DIR" \
    --mask_dir="$MASK_DIR" \
    --product_lora_path="$PRODUCT_LORA_PATH" \
    --output_dir="$OUTPUT_DIR" \
    --max_train_steps="$train_steps" \
    --checkpointing_steps="$train_steps" \
    > "${LOG_DIR}/${product}.log" 2>&1

  printf '[train_anomaly] Finished %s/%s\n' "$DATASET" "$product"
done
