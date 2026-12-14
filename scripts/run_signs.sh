#!/usr/bin/env bash
# Ubuntu: bash scripts/run_signs.sh [dataset folder] [images per class]
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:-$HOME/Documents/crop_classified_data/classify_data(board_crop)/sorted}"
COUNT="${2:-10}"

if [ ! -d "$DATASET" ]; then
  echo "Dataset folder not found: $DATASET"
  exit 1
fi
source scripts/setup_ubuntu.sh
PYTHONPATH=src .venv/bin/python -m roadsign_ocr signs --dataset "$DATASET" --per-class "$COUNT"
command -v xdg-open > /dev/null && xdg-open outputs/signs/report.html > /dev/null 2>&1 || true
