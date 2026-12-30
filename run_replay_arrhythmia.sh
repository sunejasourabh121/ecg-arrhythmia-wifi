#!/bin/bash
# Same as run_wifi.sh, but the dashboard's source label marks this as a simulated-arrhythmia demo, not live ESP32 data.
set -e
cd "$(dirname "$0")"
export ECG_MODEL_MODE=ensemble
export ECG_SOURCE_LABEL="DEMO (simulated arrhythmia)"
exec .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --no-access-log
