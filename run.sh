#!/usr/bin/env bash
# LithoLens — one-command launcher (Linux / macOS)
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "[setup] creating virtual environment..."
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip -q
  echo "[setup] installing dependencies (first run only)..."
  ./.venv/bin/pip install -r requirements.txt -q
fi

echo "[run] starting LithoLens on http://localhost:8000"
exec ./.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
