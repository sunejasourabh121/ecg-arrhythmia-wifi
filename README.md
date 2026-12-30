# ECG arrhythmia detection over Wi-Fi

Final-year team project (guide: Dr. Akash Bhoi). An ESP32 reads an AD8232 ECG front end at a nominal 250 Hz and sends the samples over Wi-Fi to a laptop, which filters the signal, finds R-peaks, classifies beats and shows a live dashboard.

**Research prototype. Not a medical device and not for diagnosis.**

## Pipeline
ESP32 + AD8232 → HTTP → FastAPI backend → filtering and R-peak detection → five-model CNN + RR-interval ensemble → web dashboard

The models run on the laptop, not on the ESP32. Classes follow the AAMI grouping: N, S, V, F, Q.

## Results (benchmark, not live sensor accuracy)
| Metric (MIT-BIH DS2) | Value |
|---|---|
| Accuracy | 92.96% |
| Five-class macro-F1 | 37.32% |

Most beats are normal, so accuracy overstates performance. Detection of the minority classes is weak.

- Thresholds were tuned on DS1 validation data.
- DS1 and DS2 include records 201 and 202 from the same person, and DS2 was explored before final model selection. This is not a strictly patient-independent or untouched holdout result.
- Live, body-connected signal quality has not been validated against a reference device.

This repository holds the runtime, firmware and trained models. It does not include training code or datasets.

## Run
Python 3.11:

    python3.11 -m venv .venv
    .venv/bin/python -m pip install -r backend/requirements.txt
    bash run_wifi.sh

Open http://127.0.0.1:8000/dashboard. On Windows, create the environment with `py -3.11 -m venv .venv`, install with `.venv\Scripts\python.exe -m pip install -r backend\requirements.txt`, then run `run_wifi.bat`.

To try it without hardware, start `bash run_replay_arrhythmia.sh`, then run `.venv/bin/python tools/replay_arrhythmia.py --rhythm mixed`. These waveforms are synthetic.

## Hardware
| AD8232 | ESP32 |
|---|---|
| 3V3 | 3V3 |
| GND | GND |
| OUTPUT | GPIO34 |
| LO+ | GPIO26 |
| LO− | GPIO27 |

Copy `wifi_secrets.h.example` to `wifi_secrets.h`, add your network details and set `SERVER_URL` in the sketch.

**Safety:** with electrodes on a person, run the board on battery only, with no USB or charger connected, and get the participant's consent. Disconnect the electrodes before flashing.
