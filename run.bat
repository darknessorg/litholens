@echo off
rem LithoLens — one-command launcher (Windows)
cd /d "%~dp0"

if not exist .venv (
  echo [setup] creating virtual environment...
  python -m venv .venv
  call .venv\Scripts\pip install --upgrade pip -q
  echo [setup] installing dependencies - first run only...
  call .venv\Scripts\pip install -r requirements.txt -q
)

echo [run] starting LithoLens on http://localhost:8000
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
