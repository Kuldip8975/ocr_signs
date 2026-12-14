#!/usr/bin/env bash
# Ubuntu: bash scripts/start_app.sh [dataset folder]
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:-$HOME/Documents/crop_classified_data/classify_data(board_crop)/sorted}"
PORT="${PORT:-8000}"
URL="http://127.0.0.1:$PORT"

if [ ! -d "$DATASET" ]; then
  echo "Dataset folder not found: $DATASET"
  exit 1
fi
source scripts/setup_ubuntu.sh

# Open the browser as soon as the application answers.
(
  for _ in $(seq 60); do
    if .venv/bin/python -c "import urllib.request; urllib.request.urlopen('$URL/api/health', timeout=2)" 2> /dev/null; then
      command -v xdg-open > /dev/null && xdg-open "$URL/#/signs" > /dev/null 2>&1
      break
    fi
    sleep 1
  done
) &
echo "Sign application: $URL/#/signs   (press Ctrl+C here to stop it; results are kept)"
ROADSIGN_OCR_DATASET="$DATASET" exec .venv/bin/python -m uvicorn roadsign_ocr.api:app \
  --app-dir src --host 127.0.0.1 --port "$PORT" --log-level warning
