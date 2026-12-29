#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"

# The target dataset sets both defaults: outputs/images/<dataset> and outputs/unet/<dataset>.
# Pass --dataset visa to switch without editing this file.
# Explicit CLI paths take precedence over optional environment overrides.
if [[ -n "${INPUT_ROOT:-}" ]]; then
  set -- --input_root "$INPUT_ROOT" "$@"
fi
if [[ -n "${OUTPUT_ROOT:-}" ]]; then
  set -- --output_root "$OUTPUT_ROOT" "$@"
fi

# === DATASET: mvtec ===
"${PYTHON_BIN}" utils/prepare_unet_dataset.py --dataset "${DATASET:-mvtec}" "$@"

# === DATASET: visa (disabled) ===
# "${PYTHON_BIN}" utils/prepare_unet_dataset.py --dataset visa "$@"
