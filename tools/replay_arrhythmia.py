#!/usr/bin/env python3
"""Replay a SIMULATED arrhythmia into the Wi-Fi backend, exactly as the ESP32 would.

This is a pipeline demonstration, NOT live data and NOT evidence of model accuracy.
The waveforms are synthetic (sums of Gaussians), so they only loosely resemble real
arrhythmias. How the model labels them says nothing about its clinical performance.
Start the backend with run_replay_arrhythmia.sh so the dashboard is labelled as a demo.

Rhythms (--rhythm):
    sinus      normal sinus rhythm at --bpm (default 72)
    pvc        every Nth beat (--every, default 5) is an early, wide beat + compensatory pause
    bigeminy   every 2nd beat is a PVC
    afib       irregularly irregular RR, no P waves, fibrillatory baseline
    tachy      sinus tachycardia (~135 BPM)
    brady      sinus bradycardia (~42 BPM)
    vt         fast wide-complex rhythm (~180 BPM), crude ventricular-tachycardia look
    mixed      cycles through all of the above on a timer (good for a demo)

Usage (from the ECG_WiFi_Project folder, backend already running):
    .venv/bin/python tools/replay_arrhythmia.py --rhythm afib
    .venv/bin/python tools/replay_arrhythmia.py --rhythm pvc --every 4
    .venv/bin/python tools/replay_arrhythmia.py --rhythm mixed
    .venv/bin/python tools/replay_arrhythmia.py --rhythm vt --dry-run 10   # no network, print stats

Power the ESP32 OFF first: two sources posting at once would interleave timestamps.
"""
import argparse, json, sys, time, urllib.request, urllib.error
import numpy as np

FS = 250                 # backend contract: 250 Hz
BATCH = 50               # same batch size as the firmware (200 ms)
CENTER, AMP = 2048, 900  # ADC mapping: R-peak ~2950, clear of the 0/4095 rails

RHYTHMS = ["sinus", "pvc", "bigeminy", "afib", "tachy", "brady", "vt", "mixed"]
# (rhythm, seconds) cycle used by --rhythm mixed
SCHEDULE = [("sinus", 12), ("pvc", 15), ("afib", 20), ("tachy", 12), ("brady", 12), ("vt", 6)]
FIXED_BPM = {"tachy": 135, "brady": 42, "vt": 180}


def _g(t, c, w, a):
    return a * np.exp(-0.5 * ((t - c) / w) ** 2)


def beat_segment(rr_s, kind, rng):
    """One beat of length rr_s, starting `pre` seconds before the R-peak."""
    n = max(int(round(rr_s * FS)), 8)
    pre = min(0.32, 0.4 * rr_s)
    t = np.arange(n) / FS - pre
    if kind == "pvc":      # early, wide, T-wave opposite to QRS (crude PVC-like shape)
        return _g(t, 0, 0.035, 1.1) + _g(t, 0.07, 0.04, -0.3) + _g(t, 0.20, 0.05, -0.35)
    if kind == "vt":       # wide, smooth, almost sinusoidal complexes
        return _g(t, 0, 0.055, 1.0) + _g(t, 0.10, 0.06, -0.55)
    qrs = _g(t, -0.04, 0.010, -0.10) + _g(t, 0, 0.012, 1.0) + _g(t, 0.04, 0.012, -0.25)
    tw = _g(t, 0.25, 0.040, 0.30)
    if kind == "afib":     # no P wave; fibrillatory waves (4-7 Hz) instead
        f = sum(0.04 * np.sin(2 * np.pi * rng.uniform(4, 7) * t + rng.uniform(0, 6.28)) for _ in range(3))
        return qrs + tw + f
    return _g(t, -0.62 * pre, 0.025, 0.12) + qrs + tw   # normal beat with P wave


class SimArrhythmia:
    """Endless stream, no loop seam: beats are generated on demand."""
    def __init__(self, rhythm, bpm, every, seed=1):
        self.rng = np.random.default_rng(seed)
        self.rhythm, self.bpm, self.every = rhythm, bpm, max(2, every)
        self.buf, self.beat_no, self.idx, self.hrv = np.zeros(0), 0, 0, 0.0

    def current_rhythm(self):
        if self.rhythm != "mixed":
            return self.rhythm
        t = (self.idx + len(self.buf)) / FS % sum(s for _, s in SCHEDULE)
        for name, secs in SCHEDULE:
            if t < secs:
                return name
            t -= secs
        return "sinus"

    def _next_beat(self):
        r = self.current_rhythm()
        self.beat_no += 1
        self.hrv = 0.8 * self.hrv + 0.2 * self.rng.normal(0, 0.03)
        rr0 = 60.0 / FIXED_BPM.get(r, self.bpm)
        if r == "afib":
            return beat_segment(max(0.32, rr0 * self.rng.uniform(0.55, 1.45)), "afib", self.rng)
        if r == "vt":
            return beat_segment(rr0 * (1 + 0.5 * self.hrv), "vt", self.rng)
        rr = max(0.3, rr0 * (1 + self.hrv))
        if r in ("pvc", "bigeminy"):
            every = 2 if r == "bigeminy" else self.every
            if self.beat_no % every == 0:
                return beat_segment(rr * 0.65, "pvc", self.rng)
            if self.beat_no % every == 1 and self.beat_no > 1:
                rr *= 1.35                                    # compensatory pause
        return beat_segment(rr, "normal", self.rng)

    def read(self, n):
        while len(self.buf) < n:
            self.buf = np.concatenate([self.buf, self._next_beat()])
        out, self.buf = self.buf[:n], self.buf[n:]
        i = np.arange(self.idx, self.idx + n); self.idx += n
        return out + 0.05 * np.sin(2 * np.pi * 0.25 * i / FS) + self.rng.normal(0, 0.01, n)


def to_adc(sig):
    return np.clip(np.round(CENTER + AMP * sig), 0, 4095).astype(int)


def post(url, samples):
    req = urllib.request.Request(url, json.dumps(samples).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2) as r:
        return r.status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--rhythm", choices=RHYTHMS, default="mixed")
    ap.add_argument("--bpm", type=float, default=72, help="base rate for sinus/pvc/bigeminy/afib")
    ap.add_argument("--every", type=int, default=5, metavar="N", help="pvc mode: every Nth beat is a PVC")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until Ctrl+C)")
    ap.add_argument("--dry-run", type=float, default=0, metavar="SEC", help="no network; print stats")
    ap.add_argument("--force", action="store_true", help="skip the 'is a live device already posting?' check")
    a = ap.parse_args()
    src = SimArrhythmia(a.rhythm, a.bpm, a.every)

    if a.dry_run:
        v = to_adc(src.read(int(a.dry_run * FS)))
        print(f"{len(v)} samples  min={v.min()} max={v.max()}  clipped={np.mean((v <= 0) | (v >= 4095)):.3%}")
        return

    url = a.host.rstrip("/") + "/ecg-data"
    try:
        h = json.load(urllib.request.urlopen(a.host.rstrip("/") + "/health", timeout=2))
    except Exception as e:
        sys.exit(f"Backend not reachable at {a.host}: {e}\nStart it with run_replay_arrhythmia.sh first.")
    if h["buffer_status"]["is_active"] and not a.force:
        sys.exit("Samples are already arriving (live ESP32?). Power it off, wait 3 s, retry (or --force).")
    urllib.request.urlopen(urllib.request.Request(a.host.rstrip("/") + "/ecg-data/reset", method="POST"), timeout=2)

    print(f"REPLAY running: SIMULATED arrhythmia ({a.rhythm}), not live data. Ctrl+C to stop.")
    t0, ts, k, last = time.monotonic(), int(time.time() * 1000) % 2**31, 0, None
    try:
        while not a.seconds or k * BATCH / FS < a.seconds:
            if a.rhythm == "mixed":
                r = src.current_rhythm()
                if r != last:
                    print(f"[{k * BATCH / FS:6.1f}s] rhythm -> {r}"); last = r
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
