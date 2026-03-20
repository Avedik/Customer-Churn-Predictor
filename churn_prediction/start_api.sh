#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python3"
PYTHONLIBS_PYTHON="$SCRIPT_DIR/../.pythonlibs/bin/python3"

# Priority 1: Use workspace .pythonlibs python if catboost is already there (dev/cached env)
if [ -f "$PYTHONLIBS_PYTHON" ] && "$PYTHONLIBS_PYTHON" -c "import catboost" 2>/dev/null; then
  echo "[start_api] Используем .pythonlibs python (пакеты уже установлены)"
  exec "$PYTHONLIBS_PYTHON" run_api.py
fi

# Priority 2: Use .venv if it already has catboost
if [ -f "$VENV_PYTHON" ] && "$VENV_PYTHON" -c "import catboost" 2>/dev/null; then
  echo "[start_api] Используем .venv python (пакеты уже установлены)"
  exec "$VENV_PYTHON" run_api.py
fi

# Need to install packages
echo "[start_api] Устанавливаю пакеты Python..."
if command -v uv &>/dev/null; then
  echo "[start_api] Используем uv (быстро ~30 сек)..."
  uv venv "$VENV_DIR" --quiet 2>/dev/null || true
  source "$VENV_DIR/bin/activate"
  uv pip install -r requirements-prod.txt --quiet 2>&1 | tail -3
  echo "[start_api] Пакеты установлены через uv."
else
  echo "[start_api] Используем pip (~4 мин)..."
  python3 -m venv "$VENV_DIR"
  "$VENV_PYTHON" -m pip install -r requirements-prod.txt --quiet 2>&1 | tail -3
  echo "[start_api] Пакеты установлены через pip."
fi

echo "[start_api] Starting FastAPI on port ${PORT:-8000}..."
exec "$VENV_PYTHON" run_api.py
