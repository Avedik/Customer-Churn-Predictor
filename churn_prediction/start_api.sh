#!/bin/bash
set -e
cd "$(dirname "$0")"

# Install Python packages if not available (first deployment)
if ! python3 -c "import catboost" 2>/dev/null; then
  echo "[start_api] Installing Python packages..."
  python3 -m pip install -r requirements-prod.txt --quiet 2>&1 | tail -5
  echo "[start_api] Packages installed."
fi

echo "[start_api] Starting FastAPI on port ${PORT:-8000}..."
exec python3 run_api.py
