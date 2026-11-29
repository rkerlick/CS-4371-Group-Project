#!/usr/bin/env bash
# Run Adaptive NAD with the project's own Python environment (.venv), whatever Python
# or conda environment the terminal has active. Creates .venv and installs
# requirements.txt the first time. Any options are passed to main.py, e.g.:
#   ./run.sh --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --run-name poison10_alpha0.5
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
    BASE="$(command -v python3 || command -v python || true)"
    if [ -z "$BASE" ]; then
        echo "No python3 found. Install Python 3.9 or newer first." >&2
        exit 1
    fi
    if ! "$BASE" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
        echo "$BASE is older than Python 3.9. Install a newer Python first." >&2
        exit 1
    fi
    echo "Creating the project environment in .venv (one time) ..."
    "$BASE" -m venv "$VENV"
fi

# Install packages if any are missing (first run, or after requirements.txt changes).
if ! "$PY" -c "import torch, numpy, pandas, sklearn, matplotlib" 2>/dev/null; then
    echo "Installing packages from requirements.txt ..."
    "$PY" -m pip install -r "$ROOT/requirements.txt"
fi

cd "$ROOT/Original Code"
mkdir -p DataLoader logs
exec "$PY" main.py "$@"
