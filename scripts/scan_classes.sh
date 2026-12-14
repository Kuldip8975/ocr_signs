#!/usr/bin/env bash
# Ubuntu: bash scripts/scan_classes.sh [images per class, or all] [dataset folder]
set -euo pipefail
cd "$(dirname "$0")/.."
COUNT="${1:-30}"
DATASET="${2:-$HOME/Documents/crop_classified_data/classify_data(board_crop)/sorted}"

if [ ! -d "$DATASET" ]; then
  echo "Dataset folder not found: $DATASET"
  exit 1
fi
source scripts/setup_ubuntu.sh
LIMIT=()
if [ "$COUNT" != "all" ]; then LIMIT=(--per-class "$COUNT"); fi
OUTPUT="outputs/signs_scan_$COUNT"
PYTHONPATH=src .venv/bin/python -m roadsign_ocr scan --dataset "$DATASET" --output "$OUTPUT" "${LIMIT[@]}"
command -v xdg-open > /dev/null && xdg-open "$OUTPUT/report.html" > /dev/null 2>&1 || true
