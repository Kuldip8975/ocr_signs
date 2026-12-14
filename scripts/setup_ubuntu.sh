# Sourced by the other scripts, from the project folder.
if [ ! -f .venv/ready ]; then
  PYTHON=""
  for name in python3.11 python3.12; do
    if command -v "$name" > /dev/null; then PYTHON="$name"; break; fi
  done
  if [ -z "$PYTHON" ]; then
    echo "Python 3.11 or 3.12 is needed. Found: $(python3 --version 2>&1 || true)"
    exit 1
  fi
  "$PYTHON" -m venv .venv || { echo "Install the $PYTHON-venv package, then try again."; exit 1; }
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/ready
fi
# Use the OCR models in this folder, if present, instead of downloading them.
if [ -d offline_models ]; then
  mkdir -p "$HOME/.paddlex/official_models"
  for model in offline_models/*/; do
    target="$HOME/.paddlex/official_models/$(basename "$model")"
    [ -e "$target" ] || cp -r "$model" "$target"
  done
fi
