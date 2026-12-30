"""
Thread-Safe ECG Data Buffer for Wireless Backend
=================================================

Adapted from SerialECGReader to handle WiFi-received ECG data instead of serial.
Provides thread-safe buffering and sampling rate estimation for backend processing.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from pc_app.src.acquisition import contiguous_window, assess_acquisition, estimate_rate


@dataclass
class ECGSample:
    """A single ECG sample received from ESP32 over WiFi"""
    timestamp_ms: int      # millis() value from ESP32
    value: int             # 12-bit ADC value (0-4095)
    lead_off_plus: bool    # True = electrode disconnected
    lead_off_minus: bool   # True = electrode disconnected


class ECGDataBuffer:
    """
    Thread-safe ECG data buffer that stores samples received from ESP32 over WiFi.

    Similar to SerialECGReader but designed for HTTP-received data instead of serial.
    """

    def __init__(self,
                 buffer_size: int = 5000,
                 sample_rate_hz: float = 250.0):
        """
        Initialize the ECG data buffer.

        Args:
            buffer_size: Maximum number of samples to store (default 5000 = ~20 seconds at 250Hz)
            sample_rate_hz: Expected sample rate in Hz (used for fallback estimation)
        """
        self.buffer_size = buffer_size
        self.sample_rate_hz = sample_rate_hz

        self._buffer: deque[ECGSample] = deque(maxlen=buffer_size)
        self._lock = threading.RLock()  # Use RLock for reentrant locking
        self._start_time: Optional[float] = None
        self._sample_count = 0
        self._last_sample_timestamp: Optional[int] = None
        self._last_arrival: Optional[float] = None

    def add_sample(self, sample: ECGSample) -> None:
        """
        Add a single ECG sample to the buffer (thread-safe).

        Args:
            sample: ECGSample to add to buffer
        """
        with self._lock:
            self._buffer.append(sample)
            self._sample_count += 1
            self._last_sample_timestamp = sample.timestamp_ms
            self._last_arrival = time.monotonic()

            # Set start time on first sample
            if self._start_time is None:
                self._start_time = time.time()

    def add_samples(self, samples: List[ECGSample]) -> None:
        """
        Add multiple ECG samples to the buffer (thread-safe).

        Args:
            samples: List of ECGSample objects to add
        """
        with self._lock:
            for sample in samples:
                self._buffer.append(sample)
            self._sample_count += len(samples)
            if samples:
                self._last_sample_timestamp = samples[-1].timestamp_ms
                self._last_arrival = time.monotonic()

            # Set start time on first sample if not set
            if self._start_time is None and samples:
                self._start_time = time.time()

    def get_samples(self, count: Optional[int] = None) -> List[ECGSample]:
        """
        Get buffered samples (thread-safe, oldest first).

        Args:
            count: Maximum number of samples to return (most recent).
                   None returns all buffered samples.

        Returns:
            List of ECGSample objects, oldest first.
        """
        with self._lock:
            if count is None or count >= len(self._buffer):
                return list(self._buffer)
            else:
                # Return the most recent `count` samples
                return list(self._buffer)[-count:]

    def get_raw_values(self, count: Optional[int] = None) -> Tuple[List[int], List[int]]:
        """
        Get raw ADC values and timestamps as parallel lists.

        Args:
            count: Maximum number of samples (most recent). None = all.

        Returns:
            Tuple of (timestamps_ms, adc_values).
        """
        samples = self.get_samples(count)
        timestamps = [s.timestamp_ms for s in samples]
        values = [s.value for s in samples]
        return timestamps, values

    def get_recent_window(self, seconds: float) -> List[ECGSample]:
        """
        Get samples from the last N seconds.

        Args:
            seconds: Number of seconds of data to retrieve

        Returns:
            List of ECGSample objects from the last N seconds
        """
        return contiguous_window(self.get_samples(), seconds)

    def get_analysis_window(self, seconds):
        """Take one consistent snapshot of samples and host freshness."""
        with self._lock:
            samples = self.get_recent_window(seconds)
            age = (time.monotonic()-self._last_arrival)*1000 if self._last_arrival is not None else None
            return samples, assess_acquisition(samples, age)

    def clear_buffer(self) -> None:
        """Clear all buffered samples."""
        with self._lock:
            self._buffer.clear()
            self._sample_count = 0
            self._start_time = None
            self._last_sample_timestamp = None
            self._last_arrival = None

    def get_buffer_status(self) -> dict:
        """
        Get current buffer status information.

        Returns:
            Dictionary with buffer statistics
        """
        with self._lock:
            duration = 0.0
            if self._start_time is not None:
                duration = time.time() - self._start_time

            return {
                "sample_count": len(self._buffer),
                "total_samples_received": self._sample_count,
                "buffer_utilization": len(self._buffer) / self.buffer_size if self.buffer_size > 0 else 0,
                "duration_seconds": duration,
                "is_active": self._last_arrival is not None and time.monotonic()-self._last_arrival <= 2,
                "last_sample_age_ms": (
                    (time.monotonic() - self._last_arrival) * 1000
                    if self._last_sample_timestamp is not None else None
                )
            }

    def estimate_sample_rate(self, min_samples: int = 10) -> float:
        """
        Estimate the actual sample rate from timestamps.
        Adapted from SerialECGReader for WiFi-received data.

        Uses median delta between consecutive timestamps.
        Falls back to expected sample rate if insufficient data.

        Args:
            min_samples: Minimum number of samples needed for estimation.

        Returns:
            Estimated sample rate in Hz.
        """
        return estimate_rate(self.get_recent_window(20), self.sample_rate_hz)

    def get_latest_sample(self) -> Optional[ECGSample]:
        """
        Get the most recent sample without removing it from buffer.

        Returns:
            Most recent ECGSample or None if buffer is empty
        """
        with self._lock:
            if self._buffer:
                return self._buffer[-1]
            return None

    def get_sample_count_since(self, timestamp_ms: int) -> int:
        """
        Get number of samples received since a specific timestamp.

        Args:
            timestamp_ms: Timestamp in milliseconds to compare against

        Returns:
            Number of samples with timestamp > timestamp_ms
        """
        with self._lock:
            count = 0
            for sample in self._buffer:
                if sample.timestamp_ms > timestamp_ms:
                    count += 1
            return count