from __future__ import annotations

"""
ECG Signal Preprocessing Pipeline
==================================

Implements the full signal processing chain from raw ECG samples to
normalized, model-ready 256-sample beat windows.

Pipeline stages:
    1. Bandpass filtering (3rd-order Butterworth, 0.5–40 Hz, zero-phase)
    2. R-peak detection (median-centered, polarity-corrected, artifact-clipped)
    3. Beat window extraction (256 samples, 0.35s before / 0.45s after R-peak)
    4. Per-beat z-score normalization

All parameters are tuned for MIT-BIH (360 Hz) and ESP32 (250 Hz) signals.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, resample, iirnotch, filtfilt


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TARGET_BEAT_SAMPLES = 256     # Fixed-length beat window for the CNN
DEFAULT_SAMPLE_RATE = 250.0   # ESP32 native sample rate (Hz)

# Bandpass filter bounds (Hz)
BANDPASS_LOW = 0.5
BANDPASS_HIGH = 40.0
BANDPASS_ORDER = 3

# Powerline notch filter defaults (Hz)
DEFAULT_NOTCH_FREQ = 50.0     # 50 Hz (India/Europe) or 60 Hz (US)
DEFAULT_NOTCH_Q = 30.0        # Quality factor

# R-peak detection parameters
MIN_PEAK_DISTANCE_SEC = 0.40    # Max ~150 BPM; avoids T-wave double-counting
PROMINENCE_SCALE = 0.8          # Fraction of signal std dev for prominence
MIN_PROMINENCE = 0.05           # Absolute minimum prominence threshold
HEIGHT_STD_SCALE = 1.0          # Number of std devs above mean for height threshold
ARTIFACT_CLIP_STD = 4.0         # Clip artifacts beyond ±4 std devs

# Beat window timing (seconds relative to R-peak)
WINDOW_BEFORE_SEC = 0.35
WINDOW_AFTER_SEC = 0.45

# BPM plausibility bounds
MIN_BPM = 30
MAX_BPM = 150
MIN_RR_SEC = 60.0 / MAX_BPM    # 0.40s
MAX_RR_SEC = 60.0 / MIN_BPM    # 2.00s


# ---------------------------------------------------------------------------
# Filters: Bandpass and Powerline Notch
# ---------------------------------------------------------------------------

def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut: float = BANDPASS_LOW,
    highcut: float = BANDPASS_HIGH,
    order: int = BANDPASS_ORDER,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth bandpass filter.

    Automatically caps the upper cutoff below the Nyquist frequency
    to prevent filter instability.

    Args:
        signal: 1-D array of raw ECG samples.
        fs: Sampling frequency in Hz.
        lowcut: Lower cutoff frequency (default 0.5 Hz).
        highcut: Upper cutoff frequency (default 40 Hz).
        order: Filter order (default 3).

    Returns:
        Filtered signal (same length as input).
    """
    nyquist = fs / 2.0

    # Cap highcut just below Nyquist to avoid filter design errors
    high = min(highcut, nyquist * 0.99)
    low = max(lowcut, 0.01)

    sos = butter(order, [low / nyquist, high / nyquist], btype="band", output="sos")
    return sosfiltfilt(sos, signal).astype(np.float32)


def notch_filter(
    signal: np.ndarray,
    fs: float,
    freq: float = DEFAULT_NOTCH_FREQ,
    quality_factor: float = DEFAULT_NOTCH_Q,
) -> np.ndarray:
    """
    Apply a zero-phase IIR notch filter to remove powerline mains interference (50 Hz or 60 Hz).

    Args:
        signal: 1-D array of ECG samples.
        fs: Sampling frequency in Hz.
        freq: Notch target frequency (default 50.0 Hz).
        quality_factor: Filter quality factor Q (default 30.0 for narrow notch).

    Returns:
        Filtered signal with powerline hum attenuated.
    """
    nyquist = fs / 2.0
    if freq >= nyquist * 0.98 or freq <= 0:
        return signal.astype(np.float32)  # Frequency above Nyquist, skip notch

    w0 = freq / nyquist
    b, a = iirnotch(w0, quality_factor)
    return filtfilt(b, a, signal).astype(np.float32)


# ---------------------------------------------------------------------------
# R-Peak Detection
# ---------------------------------------------------------------------------

def detect_r_peaks(
    signal: np.ndarray,
    fs: float,
) -> np.ndarray:
    """
    Detect R-peaks in a bandpass-filtered ECG signal.

    Steps:
        1. Center signal on its median
        2. Auto-correct polarity if inverted (ensure R-peaks are positive)
        3. Clip artifacts beyond ±4 std devs
        4. Apply distance, prominence, and height thresholds
        5. Return peak indices via scipy.signal.find_peaks

    Args:
        signal: 1-D bandpass-filtered ECG signal.
        fs: Sampling frequency in Hz.

    Returns:
        Array of integer sample indices where R-peaks were detected.
    """
    # Work on a copy
    sig = signal.astype(np.float64).copy()

    # Center on median
    sig -= np.median(sig)

    # Auto-correct polarity: R-peaks should be positive
    # If the most extreme value is negative, the signal is inverted
    if abs(np.min(sig)) > abs(np.max(sig)):
        sig = -sig

    # Clip artifacts to ±4 std devs
    std = np.std(sig)
    if std > 0:
        clip_val = ARTIFACT_CLIP_STD * std
        sig = np.clip(sig, -clip_val, clip_val)

    # Recompute statistics after clipping
    std = np.std(sig)
    mean = np.mean(sig)

    if std < 1e-10:
        return np.array([], dtype=int)

    # Detection thresholds
    min_distance_samples = int(MIN_PEAK_DISTANCE_SEC * fs)
    prominence = max(PROMINENCE_SCALE * std, MIN_PROMINENCE)
    height = mean + HEIGHT_STD_SCALE * std

    peaks, _ = find_peaks(
        sig,
        distance=min_distance_samples,
        prominence=prominence,
        height=height,
    )

    return peaks


# ---------------------------------------------------------------------------
# BPM Calculation
# ---------------------------------------------------------------------------

def bpm_from_peaks(
    peak_indices: np.ndarray,
    fs: float,
) -> float | None:
    """
    Calculate heart rate (BPM) from R-peak indices using median R-R interval.

    Uses the median rather than mean for robustness to occasional
    missed or extra detections. Filters out implausible R-R intervals
    (outside 30–150 BPM range) before computing the median.

    Args:
        peak_indices: Array of R-peak sample indices.
        fs: Sampling frequency in Hz.

    Returns:
        Estimated BPM as a float, or None if fewer than 2 valid peaks.
    """
    if len(peak_indices) < 2:
        return None

    # R-R intervals in seconds
    rr_intervals = np.diff(peak_indices) / fs

    # Filter to plausible range
    valid_rr = rr_intervals[
        (rr_intervals >= MIN_RR_SEC) & (rr_intervals <= MAX_RR_SEC)
    ]

    if len(valid_rr) == 0:
        return None

    median_rr = np.median(valid_rr)
    bpm = 60.0 / median_rr

    return round(bpm, 1)


def compute_hrv_metrics(
    peak_indices: np.ndarray,
    fs: float,
) -> dict:
    """
    Calculate clinical Heart Rate Variability (HRV) time-domain parameters
    from detected R-peak sample indices.

    Metrics computed:
        - bpm: Heart rate in beats per minute (based on median RR)
        - mean_rr_ms: Mean RR interval in milliseconds
        - sdnn_ms: Standard deviation of NN intervals in ms (overall autonomic regulation)
        - rmssd_ms: Root mean square of successive differences in ms (parasympathetic tone)
        - pnn50_pct: Percentage of successive intervals differing by > 50 ms (%)

    Args:
        peak_indices: Array of R-peak sample indices.
        fs: Sampling frequency in Hz.

    Returns:
        Dictionary of HRV metrics.
    """
    if len(peak_indices) < 2:
        return {
            "bpm": None,
            "mean_rr_ms": None,
            "sdnn_ms": None,
            "rmssd_ms": None,
            "pnn50_pct": None,
            "sd1_ms": None,
            "sd2_ms": None,
            "sd_ratio": None,
            "valid_beats": len(peak_indices),
        }

    # RR intervals in seconds
    rr_sec = np.diff(peak_indices) / fs
    valid_rr = rr_sec[(rr_sec >= MIN_RR_SEC) & (rr_sec <= MAX_RR_SEC)]

    if len(valid_rr) < 2:
        median_rr = np.median(rr_sec) if len(rr_sec) > 0 else 0.8
        bpm = 60.0 / median_rr if median_rr > 0 else 75.0
        return {
            "bpm": round(float(bpm), 1),
            "mean_rr_ms": round(float(median_rr * 1000), 1),
            "sdnn_ms": None,
            "rmssd_ms": None,
            "pnn50_pct": None,
            "sd1_ms": None,
            "sd2_ms": None,
            "sd_ratio": None,
            "valid_beats": len(peak_indices),
        }

    rr_ms = valid_rr * 1000.0
    median_rr = np.median(valid_rr)
    bpm = 60.0 / median_rr

    # SDNN: Standard deviation of NN intervals
    sdnn = np.std(rr_ms, ddof=1) if len(rr_ms) > 1 else 0.0

    # RMSSD: Root mean square of successive differences
    rr_diff = np.diff(rr_ms)
    rmssd = np.sqrt(np.mean(rr_diff ** 2)) if len(rr_diff) > 0 else 0.0

    # pNN50: Percentage of successive differences > 50 ms
    nn50 = np.sum(np.abs(rr_diff) > 50.0) if len(rr_diff) > 0 else 0
    pnn50 = (100.0 * nn50 / len(rr_diff)) if len(rr_diff) > 0 else 0.0

    # Non-linear Poincaré HRV parameters (SD1, SD2, and SD ratio)
    if len(rr_diff) > 1 and len(rr_ms) > 1:
        var_diff = np.var(rr_diff, ddof=1)
        var_rr = np.var(rr_ms, ddof=1)
        sd1 = np.sqrt(0.5 * var_diff)
        sd2_val = 2.0 * var_rr - 0.5 * var_diff
        sd2 = np.sqrt(max(0.0, sd2_val))
        sd_ratio = (sd1 / sd2) if sd2 > 1e-6 else 0.0
    else:
        sd1, sd2, sd_ratio = 0.0, 0.0, 0.0

    return {
        "bpm": round(float(bpm), 1),
        "mean_rr_ms": round(float(np.mean(rr_ms)), 1),
        "sdnn_ms": round(float(sdnn), 1),
        "rmssd_ms": round(float(rmssd), 1),
        "pnn50_pct": round(float(pnn50), 1),
        "sd1_ms": round(float(sd1), 1),
        "sd2_ms": round(float(sd2), 1),
        "sd_ratio": round(float(sd_ratio), 3),
        "valid_beats": len(peak_indices),
    }


# ---------------------------------------------------------------------------
# Beat Window Extraction
# ---------------------------------------------------------------------------

def extract_beat_window(
    signal: np.ndarray,
    peak_idx: int,
    fs: float,
    target_samples: int = TARGET_BEAT_SAMPLES,
    before_sec: float = WINDOW_BEFORE_SEC,
    after_sec: float = WINDOW_AFTER_SEC,
) -> np.ndarray | None:
    """
    Extract and normalize a fixed-length beat window around an R-peak.

    The window spans 0.35s before to 0.45s after the R-peak at the
    original sampling rate, then is resampled to exactly 256 samples
    (allowing the same model to handle both MIT-BIH 360 Hz and
    ESP32 250 Hz signals).

    Each window is z-score normalized (mean-subtracted, std-divided).

    Args:
        signal: Full 1-D ECG signal array.
        peak_idx: Sample index of the R-peak center.
        fs: Sampling frequency in Hz.
        target_samples: Output window length (default 256).
        before_sec: Seconds before R-peak to include (default 0.35).
        after_sec: Seconds after R-peak to include (default 0.45).

    Returns:
        Normalized (target_samples, 1) shaped array, or None if the
        window falls outside signal bounds.
    """
    # Convert timing to sample indices at the original rate
    before_samples = int(before_sec * fs)
    after_samples = int(after_sec * fs)

    start = peak_idx - before_samples
    end = peak_idx + after_samples

    # Bounds check
    if start < 0 or end > len(signal):
        return None

    # Extract raw window
    window = signal[start:end].astype(np.float64)

    # Resample to fixed target length
    window = resample(window, target_samples)

    # Z-score normalization
    std = np.std(window)
    if std > 1e-10:
        window = (window - np.mean(window)) / std
    else:
        window = window - np.mean(window)

    # Reshape for CNN input: (target_samples, 1)
    return window.reshape(target_samples, 1).astype(np.float32)


def extract_all_beats(
    signal: np.ndarray,
    peak_indices: np.ndarray,
    fs: float,
    target_samples: int = TARGET_BEAT_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract beat windows for all valid R-peaks in a signal.

    Args:
        signal: Full 1-D ECG signal.
        peak_indices: Array of R-peak sample indices.
        fs: Sampling frequency in Hz.
        target_samples: Output window length (default 256).

    Returns:
        Tuple of (beats, valid_peak_indices):
            - beats: (N, target_samples, 1) float32 array
            - valid_peak_indices: (N,) int array of peaks that produced
              valid windows (some may be skipped if too close to edges)
    """
    beats = []
    valid_peaks = []

    for peak_idx in peak_indices:
        window = extract_beat_window(signal, peak_idx, fs, target_samples)
        if window is not None:
            beats.append(window)
            valid_peaks.append(peak_idx)

    if len(beats) == 0:
        return (
            np.empty((0, target_samples, 1), dtype=np.float32),
            np.array([], dtype=int),
        )

    return np.array(beats, dtype=np.float32), np.array(valid_peaks, dtype=int)
