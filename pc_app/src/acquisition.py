"""Integrity guards for the fixed 250 Hz ESP32 acquisition contract.

These detect obvious acquisition failures, not clinical signal quality.
Timestamps wrap at uint32; gaps, duplicates and resets start a new segment.
"""
import math
import numpy as np

STALE_AFTER_MS = 2000
MIN_SAMPLES = 50
MAX_INTERVAL_MS = 6  # Nominal 4 ms; tolerate timer quantisation, not a missing sample.
MAX_CLIPPED_FRACTION = 0.05
# Engineering heuristics for large disturbances in raw 12-bit ADC counts.
# Not calibrated motion detection; passing these does not validate morphology.
MAX_ADC_STEP = 1024
MAX_BASELINE_SPAN = 1024


def disturbance_metrics(values):
    if len(values) < 250 or not np.all(np.isfinite(values)):
        return {'max_adc_step': 0.0, 'baseline_span_adc': 0.0}
    # Half-second medians reduce the influence of individual narrow peaks.
    blocks = [np.median(values[i:i+125]) for i in range(0, len(values)-124, 125)]
    return {'max_adc_step': float(np.max(np.abs(np.diff(values)))),
            'baseline_span_adc': float(np.ptp(blocks))}



def timestamp_delta(current, previous):
    return (int(current) - int(previous)) % (2**32)


def contiguous_window(samples, seconds):
    """Return the newest uninterrupted segment within a device-time window."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Window duration must be positive and finite')
    if not samples:
        return []
    start = len(samples) - 1
    elapsed = 0
    while start > 0:
        delta = timestamp_delta(samples[start].timestamp_ms, samples[start-1].timestamp_ms)
        if not 0 < delta <= MAX_INTERVAL_MS or elapsed + delta >= seconds * 1000:
            break
        elapsed += delta
        start -= 1
    return samples[start:]


def estimate_rate(samples, fallback=250.0):
    if len(samples) < 2:
        return fallback
    deltas = [timestamp_delta(b.timestamp_ms, a.timestamp_ms) for a,b in zip(samples,samples[1:])]
    return 1000.0 / float(np.median(deltas)) if all(0 < d <= MAX_INTERVAL_MS for d in deltas) else fallback


def assess_acquisition(samples, age_ms, value_attribute='value'):
    values = np.asarray([getattr(s,value_attribute) for s in samples], dtype=float)
    clipped = float(np.mean((values <= 0) | (values >= 4095))) if len(values) else 0.0
    status = {'available':False, 'reason':'Waiting for samples', 'last_sample_age_ms':age_ms,
              'sample_count':len(samples), 'sample_rate_hz':estimate_rate(samples),
              'clipped_fraction':clipped, 'lead_off':any(s.lead_off_plus or s.lead_off_minus for s in samples)}
    status.update(disturbance_metrics(values))
    if age_ms is None or not math.isfinite(age_ms) or age_ms > STALE_AFTER_MS:
        status['reason'] = 'No fresh samples'
    elif status['lead_off']:
        status['reason'] = 'Lead-Off Detected: electrodes disconnected in analysis window'
    elif len(samples) < MIN_SAMPLES:
        status['reason'] = 'Waiting for sufficient contiguous samples'
    elif not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 4095)):
        status['reason'] = 'Invalid ADC values'
    elif clipped >= MAX_CLIPPED_FRACTION:
        status['reason'] = 'ADC clipping: analysis paused'
    elif np.ptp(values) < 2:
        status['reason'] = 'Constant ADC input: analysis paused'
    elif status['max_adc_step'] >= MAX_ADC_STEP or status['baseline_span_adc'] >= MAX_BASELINE_SPAN:
        status['reason'] = 'Signal disturbed: large ADC step or baseline shift; keep still'
    else:
        status.update(available=True, reason='Fresh acquisition')
    return status
