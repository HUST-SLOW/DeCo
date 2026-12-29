#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Default: all target products in MVTec. Use --products bottle to select a subset.
# VisA:     DATASET=visa bash scripts/extract_foregrounds.sh
python utils/extract_foregrounds.py --dataset "${DATASET:-mvtec}" "$@"
