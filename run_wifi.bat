@echo off
cd /d "%~dp0"
set ECG_MODEL_MODE=ensemble
set ECG_SOURCE_LABEL=Live ESP32 Wi-Fi
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --no-access-log
