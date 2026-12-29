#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Enable exactly one complete dataset section below.
# To switch, comment the active section and uncomment the desired section.

# === DATASET: mvtec ===
# Edit the GPU and task settings below before running this experiment.
export CUDA_VISIBLE_DEVICES=0
export ACCELERATE_FORCE_NUM_PROCESSES=1

DATASET="mvtec"
DATA_ROOT="data/mvtec_anomaly_detection"
CHECKPOINT_ROOT="outputs/checkpoints"
LOG_DIR="outputs/logs/train_product/${DATASET}"
TRAIN_STEPS=1200
mkdir -p "$LOG_DIR"

# Keep only the products you want to train. P-LoRA uses normal images.
products=(
  bottle cable capsule carpet grid
  hazelnut leather metal_nut pill screw
  tile toothbrush transistor wood zipper
)

for product in "${products[@]}"; do
  INSTANCE_DIR="${DATA_ROOT}/${product}/train/good"
  OUTPUT_DIR="${CHECKPOINT_ROOT}/${DATASET}/${product}/product-checkpoint"
  printf '[train_product] %s/%s\n' "$DATASET" "$product"

  accelerate launch --config_file configs/accelerater_config.yaml examples/DeCo_product_main.py \
    --config=configs/deco.yaml \
    --dataset="$DATASET" \
    --product="$product" \
    --instance_data_dir="$INSTANCE_DIR" \
    --output_dir="$OUTPUT_DIR" \
    --max_train_steps="$TRAIN_STEPS" \
    --checkpointing_steps="$TRAIN_STEPS" \
    > "${LOG_DIR}/${product}.log" 2>&1

  printf '[train_product] Finished %s/%s\n' "$DATASET" "$product"
done

# === DATASET: visa (disabled) ===
# # Edit the GPU and task settings below before running this experiment.
# export CUDA_VISIBLE_DEVICES=0
# export ACCELERATE_FORCE_NUM_PROCESSES=1
#
# DATASET="visa"
# DATA_ROOT="data/visa"
# CHECKPOINT_ROOT="outputs/checkpoints"
# LOG_DIR="outputs/logs/train_product/${DATASET}"
# TRAIN_STEPS=1200
# mkdir -p "$LOG_DIR"
#
# # Keep only the products you want to train. P-LoRA uses normal images.
# products=(
#   candle capsules cashew chewinggum fryum
#   macaroni1 macaroni2 pcb1 pcb2 pcb3
#   pcb4 pipe_fryum
# )
#
# for product in "${products[@]}"; do
#   INSTANCE_DIR="${DATA_ROOT}/${product}/train/good"
#   OUTPUT_DIR="${CHECKPOINT_ROOT}/${DATASET}/${product}/product-checkpoint"
#   printf '[train_product] %s/%s\n' "$DATASET" "$product"
#
#   accelerate launch --config_file configs/accelerater_config.yaml examples/DeCo_product_main.py \
#     --config=configs/deco.yaml \
#     --dataset="$DATASET" \
#     --product="$product" \
#     --instance_data_dir="$INSTANCE_DIR" \
#     --output_dir="$OUTPUT_DIR" \
#     --max_train_steps="$TRAIN_STEPS" \
#     --checkpointing_steps="$TRAIN_STEPS" \
#     > "${LOG_DIR}/${product}.log" 2>&1
#
#   printf '[train_product] Finished %s/%s\n' "$DATASET" "$product"
# done
#
