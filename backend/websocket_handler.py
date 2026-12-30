"""
WebSocket Handler for Real-Time ECG Data Streaming
==================================================

Manages WebSocket connections and streams processed ECG data to connected clients.
"""

import asyncio
import os
import json
import math
import time
from typing import List, Set, Optional
from fastapi import WebSocket, WebSocketDisconnect
import numpy as np

from backend.ecg_processor import ECGProcessor, ECGProcessingResult
from backend.data_buffer import ECGDataBuffer, ECGSample


def _to_jsonable(obj):
    """Recursively convert numpy types and NaN/inf into JSON-safe values."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _to_jsonable(obj.item())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


class ECGWebSocketManager:
    """
    Manages WebSocket connections for real-time ECG data streaming.
    """

    def __init__(self,
                 ecg_processor: ECGProcessor,
                 data_buffer: ECGDataBuffer,
                 update_interval: float = 0.1):  # 10Hz updates
        """
        Initialize the WebSocket manager.

        Args:
            ecg_processor: Processor for ECG signal analysis
            data_buffer: Buffer containing raw ECG samples
            update_interval: How often to send updates to clients (seconds)
        """
        self.ecg_processor = ecg_processor
        self.data_buffer = data_buffer
        self.update_interval = update_interval

        self.active_connections: Set[WebSocket] = set()
        self._broadcast_task: Optional[asyncio.Task] = None
        self._running = False
        self._last_processed_timestamp: Optional[int] = None

    async def connect(self, websocket: WebSocket) -> None:
        """
        Accept a new WebSocket connection.

        Args:
            websocket: The WebSocket connection to accept
        """
        await websocket.accept()
        self.active_connections.add(websocket)
        print(f"WebSocket client connected. Total connections: {len(self.active_connections)}")

        # Start broadcast task if not already running
        if not self._running:
            await self.start_broadcast()

    def disconnect(self, websocket: WebSocket) -> None:
        """
        Remove a WebSocket connection.

        Args:
            websocket: The WebSocket connection to remove
        """
        self.active_connections.discard(websocket)
        print(f"WebSocket client disconnected. Total connections: {len(self.active_connections)}")


    async def start_broadcast(self) -> None:
        """Start the background task that broadcasts processed data to clients."""
        if self._running:
            return

        self._running = True
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())
        print("ECG WebSocket broadcast started")

    async def stop_broadcast(self) -> None:
        """Stop the background broadcast task."""
        self._running = False
        if self._broadcast_task:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
            self._broadcast_task = None
        print("ECG WebSocket broadcast stopped")

    async def _broadcast_loop(self) -> None:
        """
        Background loop that processes ECG data and broadcasts to all connected clients.
        Runs at the specified update interval.
        """
        while self._running:
            try:
                if not self.active_connections:
                    await asyncio.sleep(self.update_interval)
                    continue
                seconds = 20.0 if self.ecg_processor.inference_mode == 'ensemble' else 5.0
                recent_samples, acquisition = self.data_buffer.get_analysis_window(seconds)
                metadata = {
                    'buffer_status':self.data_buffer.get_buffer_status(),
                    'inference_mode':self.ecg_processor.inference_mode,
                    'classification_available':self.ecg_processor.model is not None,
                    'source':os.environ.get('ECG_SOURCE_LABEL', 'Live ESP32 Wi-Fi'),
                    'acquisition':acquisition,
                }
                if not acquisition['available']:
                    await self._broadcast_to_all(dict(metadata, status='signal_unavailable', reason=acquisition['reason']))
                    await asyncio.sleep(self.update_interval)
                    continue
                captured_at = time.monotonic() - acquisition['last_sample_age_ms']/1000
                fs = acquisition['sample_rate_hz']
                processing_result = await asyncio.to_thread(
                    self.ecg_processor.process_ecg_data,
                    np.asarray([s.value for s in recent_samples], dtype=float), fs=fs,
                    enable_notch=True, notch_freq=50.0)
                if time.monotonic() - captured_at > 2:
                    await self._broadcast_to_all(dict(metadata, status='signal_unavailable', reason='Processing exceeded data freshness limit'))
                else:
                    broadcast_data = self._prepare_broadcast_data(processing_result, fs)
                    broadcast_data.update(metadata)
                    await self._broadcast_to_all(broadcast_data)

                # Wait for next update interval
                await asyncio.sleep(self.update_interval)

            except Exception as e:
                print(f"Error in WebSocket broadcast loop: {e}")
                await self._broadcast_to_all({'status':'signal_unavailable', 'reason':'Processing unavailable'})
                await asyncio.sleep(self.update_interval)  # Continue despite errors

    def _prepare_broadcast_data(self,
                               processing_result: ECGProcessingResult, fs: float = 250.0) -> dict:
        """
        Prepare processed ECG data for WebSocket broadcast.

        Args:
            processing_result: Result from ECG processing

        Returns:
            Dictionary ready for JSON serialization
        """
        # Limit data sizes to prevent overwhelming WebSocket connection
        max_waveforms = 5
        max_beats = 10
        max_r_peaks_display = 50

        # Prepare waveform data (limit number of beats sent)
        waveforms = []
        for i, waveform in enumerate(processing_result.waveforms[:max_waveforms]):
            waveforms.append({
                "data": waveform.tolist(),
                "beat_index": i
            })

        # Prepare R-peak data (limit for performance)
        r_peaks = []
        if len(processing_result.r_peaks) > 0:
            # Show every Nth peak to avoid overload, or first N peaks
            step = max(1, len(processing_result.r_peaks) // max_r_peaks_display)
            for i in range(0, len(processing_result.r_peaks), step):
                r_peaks.append(int(processing_result.r_peaks[i]))

        # Prepare beat classifications (limit number sent)
        beat_classifications = []
        for i, bc in enumerate(processing_result.beat_classifications):
            beat_classifications.append({
                "beat_index": bc["beat_index"],
                "label": bc["label"],
                "class_name": bc["class_name"],
                "confidence": bc["confidence"]
            })

        # Prepare filtered signal data for waveform display (downsample for performance)
        filtered_signal = processing_result.filtered_signal
        if len(filtered_signal) > 1000:
            # Downsample to max 1000 points for display
            step = max(1, int(np.ceil(len(filtered_signal) / 1000)))
            filtered_signal_display = filtered_signal[::step].tolist()
            # Create corresponding time array
            time_display = (np.arange(len(filtered_signal_display)) * step /
                            fs).tolist()
        else:
            filtered_signal_display = filtered_signal.tolist()
            time_display = (np.arange(len(filtered_signal)) / fs).tolist()

        # RR intervals (ms) for the Poincare plot
        fs_est = fs
        rr_intervals = []
        if len(processing_result.r_peaks) > 2:
            rr_intervals = (np.diff(processing_result.r_peaks) / fs_est * 1000.0).tolist()

        return {
            "timestamp": processing_result.timestamp,
            "classification_available": self.ecg_processor.model is not None,
            "rr_intervals": rr_intervals,
            "heart_rate": processing_result.heart_rate,
            "filtered_signal": {
                "data": filtered_signal_display,
                "time": time_display,
                "sample_rate": fs
            },
            "r_peaks": r_peaks,
            "hrv_metrics": processing_result.hrv_metrics,
            "beat_classifications": beat_classifications,
            "waveforms": waveforms,
            "risk_score": processing_result.risk_score,
            "buffer_status": self.data_buffer.get_buffer_status()
        }

    async def _broadcast_to_all(self, data: dict) -> None:
        """
        Broadcast data to all connected WebSocket clients.

        Args:
            data: Dictionary to broadcast (will be JSON serialized)
        """
        if not self.active_connections:
            return

        # Convert to JSON string
        json_data = json.dumps(_to_jsonable(data))

        # Create list of connections to remove (those that fail)
        disconnected = set()

        # Send to all connected clients
        for websocket in self.active_connections.copy():
            try:
                await asyncio.wait_for(websocket.send_text(json_data), timeout=1.0)
            except Exception as e:
                print(f"Failed to send to WebSocket client: {e}")
                disconnected.add(websocket)

        # Remove disconnected clients
        for websocket in disconnected:
            self.disconnect(websocket)