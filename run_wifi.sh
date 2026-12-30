#!/bin/bash
set -e
cd "$(dirname "$0")"
export ECG_MODEL_MODE=ensemble
export ECG_SOURCE_LABEL="Live ESP32 Wi-Fi"
exec .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --no-access-log
