#!/usr/bin/env python3
"""Replay a SIMULATED (or file-based) ECG into the Wi-Fi backend, exactly as the ESP32 would.

This is a pipeline demonstration, NOT live data and NOT evidence of model accuracy.
Start the backend with run_replay.sh so the dashboard is labelled as a replay.

Usage (from the extracted ECG_WiFi_Project folder, backend already running):
    .venv/bin/python tools/replay_ecg.py                      # simulated sinus rhythm, 72 BPM
    .venv/bin/python tools/replay_ecg.py --bpm 85
    .venv/bin/python tools/replay_ecg.py --ectopic 7          # every 7th beat is an early wide beat (visual demo only)
    .venv/bin/python tools/replay_ecg.py --csv my_ecg.csv --csv-fs 360   # your own recording (one value per line, or last column)
    .venv/bin/python tools/replay_ecg.py --dry-run 10         # no network: print stats for 10 s of signal

Power the ESP32 OFF first: two sources posting at once would interleave timestamps and the
backend would (correctly) treat the stream as broken.
"""
import argparse, json, math, sys, time, urllib.request, urllib.error
import numpy as np

FS = 250                 # backend contract: 250 Hz
BATCH = 50               # same batch size as the firmware (200 ms)
CENTER, AMP = 2048, 900  # ADC mapping: R-peak ~2950, well clear of the 0/4095 clipping rails


def _g(t, c, w, a):
    return a * np.exp(-0.5 * ((t - c) / w) ** 2)


def beat_segment(rr_s, wide=False):
    """One beat: P-QRS-T built from Gaussians, sampled from -0.32 s to rr-0.32 s around the R-peak."""
    n = int(round(rr_s * FS))
    t = np.arange(n) / FS - 0.32
    if wide:   # early, wide, T-wave opposite to QRS: crude ectopic-LOOKING shape, for visuals only
        return _g(t, 0, 0.035, 1.1) + _g(t, 0.07, 0.04, -0.3) + _g(t, 0.30, 0.06, -0.35)
    return (_g(t, -0.20, 0.025, 0.12) + _g(t, -0.04, 0.010, -0.10) + _g(t, 0, 0.012, 1.0)
            + _g(t, 0.04, 0.012, -0.25) + _g(t, 0.25, 0.040, 0.30))


class SimECG:
    """Endless stream, no loop seam: beats are generated on demand."""
    def __init__(self, bpm, ectopic_every, seed=1):
        self.rng = np.random.default_rng(seed)
        self.rr0, self.every = 60.0 / bpm, ectopic_every
        self.buf, self.beat_no, self.idx, self.hrv = np.zeros(0), 0, 0, 0.0
    def _next_beat(self):
        self.beat_no += 1
        self.hrv = 0.8 * self.hrv + 0.2 * self.rng.normal(0, 0.03)     # smooth, small variability
        rr = max(0.6, self.rr0 * (1 + self.hrv))
        if self.every and self.beat_no % self.every == 0:
            return np.concatenate([beat_segment(rr * 0.65, wide=True), np.zeros(0)])[: int(rr * 0.65 * FS)], True
        if self.every and self.beat_no % self.every == 1 and self.beat_no > 1:
            rr *= 1.35                                                  # compensatory pause
        return beat_segment(rr), False
    def read(self, n):
        while len(self.buf) < n:
            seg, _ = self._next_beat()
            self.buf = np.concatenate([self.buf, seg])
        out, self.buf = self.buf[:n], self.buf[n:]
        i = np.arange(self.idx, self.idx + n); self.idx += n
        out = out + 0.05 * np.sin(2 * np.pi * 0.25 * i / FS) + self.rng.normal(0, 0.01, n)
        return out


class FileECG:
    def __init__(self, path, fs_in):
        vals = []
        for line in open(path):
            parts = line.replace(";", ",").split(",")
            try: vals.append(float(parts[-1]))
            except ValueError: continue            # header / junk line
        x = np.asarray(vals, float)
        if len(x) < fs_in * 5: sys.exit("CSV has fewer than 5 seconds of numeric data")
        n_out = int(len(x) * FS / fs_in)
        x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)
        x -= np.median(x); x /= max(np.percentile(np.abs(x), 99.5), 1e-9)
        self.x, self.pos = np.clip(x, -1.2, 1.2), 0
    def read(self, n):
        idx = (np.arange(self.pos, self.pos + n)) % len(self.x); self.pos += n   # loops (seam may glitch once per pass)
        return self.x[idx]


def to_adc(sig):
    return np.clip(np.round(CENTER + AMP * sig), 0, 4095).astype(int)


def post(url, samples):
    req = urllib.request.Request(url, json.dumps(samples).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2) as r:
        return r.status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--bpm", type=float, default=72)
    ap.add_argument("--ectopic", type=int, default=0, metavar="N", help="every Nth beat early+wide (visual demo only)")
    ap.add_argument("--csv"); ap.add_argument("--csv-fs", type=float, default=360)
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = run until Ctrl+C)")
    ap.add_argument("--dry-run", type=float, default=0, metavar="SEC", help="no network; generate SEC seconds and print stats")
    ap.add_argument("--force", action="store_true", help="skip the 'is a live device already posting?' check")
    a = ap.parse_args()
    src = FileECG(a.csv, a.csv_fs) if a.csv else SimECG(a.bpm, a.ectopic)

    if a.dry_run:
        v = to_adc(src.read(int(a.dry_run * FS)))
        print(f"{len(v)} samples  min={v.min()} max={v.max()}  clipped={np.mean((v<=0)|(v>=4095)):.3%}")
        return

    url = a.host.rstrip("/") + "/ecg-data"
    try:
        h = json.load(urllib.request.urlopen(a.host.rstrip("/") + "/health", timeout=2))
    except Exception as e:
        sys.exit(f"Backend not reachable at {a.host}: {e}\nStart it with run_replay.sh first.")
    if h["buffer_status"]["is_active"] and not a.force:
        sys.exit("Samples are already arriving (live ESP32?). Power it off, wait 3 s, retry (or --force).")
    requests = urllib.request.Request(a.host.rstrip("/") + "/ecg-data/reset", method="POST")
    urllib.request.urlopen(requests, timeout=2)           # start from an empty buffer

    print("REPLAY running: simulated/recorded data, not live. Ctrl+C to stop.")
    t0, ts, k = time.monotonic(), int(time.time() * 1000) % 2**31, 0
    try:
        while not a.seconds or k * BATCH / FS < a.seconds:
            vals = to_adc(src.read(BATCH))
            batch = [{"timestamp": (ts + (k * BATCH + i) * 4) & 0xFFFFFFFF, "value": int(vals[i]),
                      "lead_off_plus": 0, "lead_off_minus": 0} for i in range(BATCH)]
            k += 1
            wait = t0 + k * BATCH / FS - time.monotonic()      # pace to real time, no drift
            if wait > 0: time.sleep(wait)
            try: post(url, batch)
            except (urllib.error.URLError, TimeoutError) as e: print("post failed:", e)
    except KeyboardInterrupt:
        pass
    print("stopped.")


if __name__ == "__main__":
    main()
