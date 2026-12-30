"""
Main FastAPI Application for Wireless ECG Backend
================================================

Receives ECG data from ESP32 over WiFi, processes it using the same algorithms
as the original PC application, and serves it to web clients via REST API and WebSocket.
"""

import os
import time
import asyncio
import json
from datetime import datetime
from typing import List, Optional, Annotated
from pydantic import BaseModel, Field, StrictInt
from pathlib import Path
import numpy as np

from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from functools import lru_cache
import uvicorn

from backend.ecg_processor import ECGProcessor
from backend.data_buffer import ECGDataBuffer, ECGSample
from backend.websocket_handler import ECGWebSocketManager

CLASS_LABELS = ['N', 'S', 'V', 'F', 'Q']

class IncomingSample(BaseModel):
    timestamp: Annotated[StrictInt, Field(ge=0, le=4294967295)]
    value: Annotated[StrictInt, Field(ge=0, le=4095)]
    lead_off_plus: Annotated[StrictInt, Field(ge=0, le=1)]
    lead_off_minus: Annotated[StrictInt, Field(ge=0, le=1)]


# Initialize FastAPI app
app = FastAPI(
    title="Wireless ECG Backend",
    description="Backend for wireless ECG anomaly detection system",
    version="1.0.0"
)

# Add CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific frontend URL
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
ecg_processor = ECGProcessor(inference_mode=os.environ.get("ECG_MODEL_MODE", "legacy"))
data_buffer = ECGDataBuffer(buffer_size=5000)  # ~20 seconds at 250Hz
websocket_manager = ECGWebSocketManager(ecg_processor, data_buffer, update_interval=0.2)  # 5Hz updates

# Background task for managing WebSocket broadcast
broadcast_task: Optional[asyncio.Task] = None


@app.on_event("startup")
async def startup_event():
    """Start background tasks when application starts."""
    global broadcast_task
    await websocket_manager.start_broadcast()
    print("ECG Backend started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up when application shuts down."""
    global broadcast_task
    await websocket_manager.stop_broadcast()
    print("ECG Backend shutting down")


# ============================================================================
# ESP32 Data Reception Endpoint
# ============================================================================

@app.post("/ecg-data")
async def receive_ecg_data(samples: Annotated[List[IncomingSample], Body(min_length=1, max_length=500)]):
    """
    Receive ECG data from ESP32 via HTTP POST.

    Expected format from ESP32 (batched):
    [
        {"timestamp": <millis>, "value": <raw_adc>, "lead_off_plus": <0|1>, "lead_off_minus": <0|1>},
        ...
    ]

    Args:
        samples: List of ECG samples from ESP32

    Returns:
        JSON response indicating success
    """
    try:
        # Convert to ECGSample objects
        ecg_samples = []
        for sample_dict in samples:
            sample = ECGSample(
                timestamp_ms=int(sample_dict.timestamp),
                value=int(sample_dict.value),
                lead_off_plus=bool(sample_dict.lead_off_plus),
                lead_off_minus=bool(sample_dict.lead_off_minus)
            )
            ecg_samples.append(sample)

        # Add samples to buffer
        data_buffer.add_samples(ecg_samples)

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "samples_received": len(samples),
                "buffer_size": len(data_buffer.get_samples())
            }
        )

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Error processing ECG data: {str(e)}"
        )


# ============================================================================
# REST API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with basic information."""
    return {
        "message": "Wireless ECG Backend",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "POST /ecg-data": "Receive ECG data from ESP32",
            "GET /ecg-data/recent": "Get recent raw ECG data",
            "GET /ecg-data/processed": "Get processed ECG data with classifications",
            "GET /ecg-data/metrics": "Get HRV and risk metrics",
            "GET /ecg-data/beats": "Get beat-by-beat classification results",
            "WS /ecg-data/ws": "WebSocket for real-time data streaming",
            "POST /ecg-data/reset": "Clear data buffers"
        }
    }


@app.get("/ecg-data/recent")
async def get_recent_data(seconds: float = Query(10.0, gt=0, le=20, allow_inf_nan=False)):
    """
    Get recent raw ECG data from the buffer.

    Args:
        seconds: Number of seconds of data to retrieve (default 10.0)

    Returns:
        JSON with timestamps and raw ADC values
    """
    try:
        samples = data_buffer.get_recent_window(seconds)
        if not samples:
            return JSONResponse(
                status_code=404,
                content={"error": "No data available"}
            )

        timestamps = [s.timestamp_ms for s in samples]
        values = [s.value for s in samples]

        return {
            "timestamps": timestamps,
            "values": values,
            "sample_rate": data_buffer.estimate_sample_rate(),
            "count": len(samples),
            "duration_seconds": seconds
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving recent data: {str(e)}"
        )


@app.get("/ecg-data/processed")
async def get_processed_data(seconds: float = Query(5.0, gt=0, le=20, allow_inf_nan=False)):
    """
    Get processed ECG data (filtered signal, R-peaks, classifications).

    Args:
        seconds: Number of seconds of data to process (default 5.0)

    Returns:
        JSON with processed signal data and classifications
    """
    try:
        # Get recent samples for processing
        snapshot_at = time.monotonic()
        raw_samples, acquisition = data_buffer.get_analysis_window(seconds)
        if not acquisition['available']:
            return JSONResponse(status_code=409, content={"status":"signal_unavailable", "reason":acquisition['reason'], "acquisition":acquisition})
        if len(raw_samples) < 50:  # Need minimum samples for processing
            return JSONResponse(
                status_code=400,
                content={"error": f"Insufficient data for processing (need at least 50 samples, got {len(raw_samples)})"}
            )

        if any(sample.lead_off_plus or sample.lead_off_minus for sample in raw_samples):
            return JSONResponse(status_code=409, content={"error": "Electrodes disconnected in analysis window"})

        # Convert to numpy array
        timestamps = [sample.timestamp_ms for sample in raw_samples]
        values = [sample.value for sample in raw_samples]
        raw_signal = np.array(values, dtype=np.float64)

        # Process the ECG data
        fs = acquisition["sample_rate_hz"]
        processing_result = await asyncio.to_thread(
            ecg_processor.process_ecg_data, raw_signal,
            fs=fs,
            enable_notch=True,
            notch_freq=50.0
        )
        if acquisition['last_sample_age_ms'] + (time.monotonic()-snapshot_at)*1000 > 2000:
            return JSONResponse(status_code=409, content={'status':'signal_unavailable', 'reason':'Processing exceeded data freshness limit'})

        # Prepare response (limit data sizes for performance)
        max_signal_points = 1000
        filtered_signal = processing_result.filtered_signal
        if len(filtered_signal) > max_signal_points:
            step = int(np.ceil(len(filtered_signal) / max_signal_points))
            filtered_signal = filtered_signal[::step]
            time_points = np.arange(len(filtered_signal)) * step / fs
        else:
            time_points = np.arange(len(filtered_signal)) / fs

        return {
            "timestamp": processing_result.timestamp,
            "filtered_signal": {
                "data": filtered_signal.tolist(),
                "time": time_points.tolist(),
                "sample_rate": fs
            },
            "r_peaks": [int(p) for p in processing_result.r_peaks[:50]],  # Limit to first 50
            "heart_rate": processing_result.heart_rate,
            "beat_count": len(processing_result.beat_classifications),
            "sample_rate": fs
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing ECG data: {str(e)}"
        )


@app.get("/ecg-data/metrics")
async def get_hrv_metrics(seconds: float = Query(10.0, gt=0, le=20, allow_inf_nan=False)):
    """
    Get HRV metrics and risk score from recent ECG data.

    Args:
        seconds: Number of seconds of data to analyze (default 10.0)

    Returns:
        JSON with HRV metrics and risk assessment
    """
    try:
        # Get recent samples for processing
        snapshot_at = time.monotonic()
        raw_samples, acquisition = data_buffer.get_analysis_window(seconds)
        if not acquisition['available']:
            return JSONResponse(status_code=409, content={"status":"signal_unavailable", "reason":acquisition['reason'], "acquisition":acquisition})
        if len(raw_samples) < 50:
            return JSONResponse(
                status_code=400,
                content={"error": f"Insufficient data for metrics (need at least 50 samples, got {len(raw_samples)})"}
            )

        if any(sample.lead_off_plus or sample.lead_off_minus for sample in raw_samples):
            return JSONResponse(status_code=409, content={"error": "Electrodes disconnected in analysis window"})

        # Convert to numpy array
        timestamps = [sample.timestamp_ms for sample in raw_samples]
        values = [sample.value for sample in raw_samples]
        raw_signal = np.array(values, dtype=np.float64)

        # Process the ECG data
        fs = acquisition["sample_rate_hz"]
        processing_result = await asyncio.to_thread(
            ecg_processor.process_ecg_data, raw_signal,
            fs=fs,
            enable_notch=True,
            notch_freq=50.0
        )
        if acquisition['last_sample_age_ms'] + (time.monotonic()-snapshot_at)*1000 > 2000:
            return JSONResponse(status_code=409, content={'status':'signal_unavailable', 'reason':'Processing exceeded data freshness limit'})

        return {
            "timestamp": processing_result.timestamp,
            "hrv_metrics": processing_result.hrv_metrics,
            "risk_score": processing_result.risk_score,
            "beat_classifications": processing_result.beat_classifications,
            "sample_rate": fs,
            "analyzed_duration_seconds": seconds,
            "total_beats": len(processing_result.beat_classifications)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error computing HRV metrics: {str(e)}"
        )


@app.get("/ecg-data/beats")
async def get_beat_classifications(seconds: float = Query(10.0, gt=0, le=20, allow_inf_nan=False)):
    """
    Get detailed beat-by-beat classification results.

    Args:
        seconds: Number of seconds of data to analyze (default 10.0)

    Returns:
        JSON with detailed beat classifications
    """
    try:
        # Get recent samples for processing
        snapshot_at = time.monotonic()
        raw_samples, acquisition = data_buffer.get_analysis_window(seconds)
        if not acquisition['available']:
            return JSONResponse(status_code=409, content={"status":"signal_unavailable", "reason":acquisition['reason'], "acquisition":acquisition})
        if len(raw_samples) < 50:
            return JSONResponse(
                status_code=400,
                content={"error": f"Insufficient data for beat analysis (need at least 50 samples, got {len(raw_samples)})"}
            )

        if any(sample.lead_off_plus or sample.lead_off_minus for sample in raw_samples):
            return JSONResponse(status_code=409, content={"error": "Electrodes disconnected in analysis window"})

        # Convert to numpy array
        timestamps = [sample.timestamp_ms for sample in raw_samples]
        values = [sample.value for sample in raw_samples]
        raw_signal = np.array(values, dtype=np.float64)

        # Process the ECG data
        fs = acquisition["sample_rate_hz"]
        processing_result = await asyncio.to_thread(
            ecg_processor.process_ecg_data, raw_signal,
            fs=fs,
            enable_notch=True,
            notch_freq=50.0
        )
        if acquisition['last_sample_age_ms'] + (time.monotonic()-snapshot_at)*1000 > 2000:
            return JSONResponse(status_code=409, content={'status':'signal_unavailable', 'reason':'Processing exceeded data freshness limit'})

        # Prepare detailed beat information
        detailed_beats = []
        for i, bc in enumerate(processing_result.beat_classifications):
            # Find corresponding R-peak if available
            peak_index = None
            if i < len(processing_result.r_peaks):
                peak_index = bc.get("r_peak_sample_index")

            detailed_beats.append({
                "beat_index": i,
                "r_peak_sample_index": peak_index,
                "r_peak_time_sec": peak_index / fs if peak_index is not None else None,
                "label": bc["label"],
                "class_name": bc["class_name"],
                "confidence": bc["confidence"],
                "probabilities": bc["probabilities"]
            })

        return {
            "timestamp": processing_result.timestamp,
            "beats": detailed_beats,
            "summary": {
                "total_beats": len(detailed_beats),
                "beat_counts": {
                    label: sum(1 for b in detailed_beats if b["label"] == label)
                    for label in CLASS_LABELS
                },
                "heart_rate": processing_result.heart_rate,
                "hrv_metrics": processing_result.hrv_metrics,
                "risk_score": processing_result.risk_score
            },
            "sample_rate": fs,
            "analyzed_duration_seconds": seconds
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving beat classifications: {str(e)}"
        )


@app.post("/ecg-data/reset")
async def reset_data_buffers():
    """
    Clear all data buffers and reset processing state.

    Returns:
        JSON response indicating success
    """
    try:
        data_buffer.clear_buffer()
        # Note: We don't reset the ECG processor as it maintains model state

        return {
            "status": "success",
            "message": "Data buffers cleared",
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error resetting data buffers: {str(e)}"
        )


# ============================================================================
# WebSocket Endpoint
# ============================================================================

@app.websocket("/ecg-data/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time ECG data streaming.

    Clients can connect to this endpoint to receive processed ECG data
    in real-time as it's received from the ESP32.
    """
    await websocket_manager.connect(websocket)
    try:
        while True:
            # Keep connection alive - actual data sending handled by broadcast task
            # We can receive messages from client if needed (e.g., configuration changes)
            data = await websocket.receive_text()
            # Echo back or handle client messages as needed
            await websocket.send_text(f"Echo: {data}")
    except WebSocketDisconnect:
        websocket_manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        websocket_manager.disconnect(websocket)


# ============================================================================
# Health Check Endpoint
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "buffer_status": data_buffer.get_buffer_status(),
        "websocket_connections": len(websocket_manager.active_connections),
        "ecg_processor_ready": ecg_processor.model is not None,
        "model_type": ecg_processor.model_type,
        "inference_mode": ecg_processor.inference_mode,
        "classification_available": ecg_processor.model is not None
    }


# ============================================================================
# Run Application
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    return FileResponse(Path(__file__).resolve().parents[1] / "frontend" / "index.html")


@lru_cache(maxsize=1)
def local_plotly_script():
    """Use the installed Plotly dependency so the dashboard starts offline."""
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


@app.get('/assets/plotly.min.js', include_in_schema=False)
async def plotly_asset():
    return Response(local_plotly_script(), media_type='application/javascript',
                    headers={'Cache-Control':'public, max-age=86400'})
