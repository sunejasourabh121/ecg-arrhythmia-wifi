"""
ECG Signal Processor for Wireless Backend
=========================================

Reuses the signal processing and classification logic from the original PC application
to process ECG data received from ESP32 over WiFi.
"""

import numpy as np
from pc_app.src.prediction_summary import summarize_predictions
from scipy.signal import butter, sosfiltfilt, find_peaks, resample, iirnotch, filtfilt
import json
import os
import sys
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass

# Try to import TensorFlow, but handle gracefully if not available
TENSORFLOW_AVAILABLE = False
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("Warning: TensorFlow not available. Classification unavailable.")
    TENSORFLOW_AVAILABLE = False

from pc_app.src.preprocess import (
    bandpass_filter, notch_filter, detect_r_peaks, extract_all_beats,
    compute_hrv_metrics, DEFAULT_SAMPLE_RATE,
)
from pc_app.src.ensemble import EnsemblePredictor, rr_features
from pc_app.src.mitbih_labels import CLASS_LABELS, get_class_name

# Constants (matching original PC application)
TARGET_BEAT_SAMPLES = 256
DEFAULT_SAMPLE_RATE = 250.0  # ESP32 native sample rate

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

@dataclass
class ECGProcessingResult:
    """Container for ECG processing results"""
    filtered_signal: np.ndarray
    r_peaks: np.ndarray
    heart_rate: Optional[float]
    hrv_metrics: Dict
    beat_classifications: List[Dict]
    waveforms: List[np.ndarray]
    risk_score: Dict
    timestamp: float

class ECGProcessor:
    """
    Processes ECG signals using the same algorithms as the original PC application.
    Handles filtering, R-peak detection, beat extraction, classification, and metrics.
    """

    def __init__(self, model_path: str = None, label_map_path: str = None, inference_mode: str = "legacy", ensemble_dir=None):
        """
        Initialize the ECG processor.

        Args:
            model_path: Path to the trained model file (.keras or .tflite)
            label_map_path: Path to the label map JSON file
        """
        # Set up paths relative to pc_app/models if not provided
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), '..', 'pc_app', 'models', 'ecg_aami_cnn.keras')
        if label_map_path is None:
            label_map_path = os.path.join(os.path.dirname(__file__), '..', 'pc_app', 'models', 'label_map.json')

        self.inference_mode = inference_mode
        self.ensemble_dir = ensemble_dir
        self.model_path = model_path
        self.label_map_path = label_map_path
        self.model = None
        self.model_type = None
        self.label_map = {"labels": CLASS_LABELS}

        # Load model and label map
        self._load_model()
        self._load_label_map()

    def _load_model(self):
        """Keep acquisition usable on failure, but never fabricate classifications."""
        self.model_error = None
        try:
            if self.inference_mode == "ensemble":
                self.model = EnsemblePredictor.load(self.ensemble_dir) if self.ensemble_dir else EnsemblePredictor.load()
                self.model_type = "ensemble"
                return
            if self.inference_mode != "legacy":
                raise ValueError("Unknown inference mode")
            if not TENSORFLOW_AVAILABLE:
                raise RuntimeError("TensorFlow is unavailable")
            if not os.path.isfile(self.model_path):
                raise FileNotFoundError(self.model_path)
            if self.model_path.endswith('.keras'):
                self.model = tf.keras.models.load_model(self.model_path, compile=False)
                self.model_type = "keras"
            elif self.model_path.endswith('.tflite'):
                self.model = tf.lite.Interpreter(model_path=self.model_path)
                self.model.allocate_tensors()
                self.model_type = "tflite"
            else:
                raise ValueError("Unsupported model format")
        except Exception as exc:
            self.model = None
            self.model_type = None
            self.model_error = str(exc)

    def _load_label_map(self):
        """Load label map from JSON file"""
        try:
            if os.path.exists(self.label_map_path):
                with open(self.label_map_path, 'r') as f:
                    self.label_map = json.load(f)
                print(f"Label map loaded from {self.label_map_path}")
            else:
                print(f"Warning: Label map file not found at {self.label_map_path}")
                # Use default labels
                self.label_map = {"labels": CLASS_LABELS}
        except Exception as e:
            print(f"Error loading label map: {e}")
            self.label_map = {"labels": CLASS_LABELS}

    def preprocess_signal(self,
                         raw_signal: np.ndarray,
                         fs: float = DEFAULT_SAMPLE_RATE,
                         enable_notch: bool = True,
                         notch_freq: float = DEFAULT_NOTCH_FREQ) -> np.ndarray:
        """
        Apply preprocessing filters to raw ECG signal.

        Args:
            raw_signal: Raw ECG samples from ESP32
            fs: Sampling frequency in Hz
            enable_notch: Whether to apply notch filter
            notch_freq: Notch frequency (50.0 or 60.0 Hz)

        Returns:
            Preprocessed signal
        """
        if self.model_type == "ensemble":
            enable_notch, notch_freq = True, 50.0

        # Apply bandpass filter
        filtered = bandpass_filter(raw_signal, fs,
                                 lowcut=BANDPASS_LOW,
                                 highcut=BANDPASS_HIGH,
                                 order=BANDPASS_ORDER)

        # Apply notch filter if enabled
        if enable_notch:
            filtered = notch_filter(filtered, fs,
                                  freq=notch_freq,
                                  quality_factor=DEFAULT_NOTCH_Q)

        return filtered

    def detect_r_peaks(self,
                      filtered_signal: np.ndarray,
                      fs: float = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """
        Detect R-peaks in filtered ECG signal.

        Args:
            filtered_signal: Preprocessed ECG signal
            fs: Sampling frequency in Hz

        Returns:
            Array of R-peak sample indices
        """
        return detect_r_peaks(filtered_signal, fs)

    def extract_beats(self,
                     filtered_signal: np.ndarray,
                     r_peaks: np.ndarray,
                     fs: float = DEFAULT_SAMPLE_RATE) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract beat windows around detected R-peaks.

        Args:
            filtered_signal: Preprocessed ECG signal
            r_peaks: Array of R-peak sample indices
            fs: Sampling frequency in Hz

        Returns:
            Tuple of (beats, valid_peak_indices)
        """
        return extract_all_beats(filtered_signal, r_peaks, fs, TARGET_BEAT_SAMPLES)

    def classify_beats(self,
                      beats: np.ndarray, rr: np.ndarray = None) -> List[Dict]:
        """
        Classify beat windows using the selected trained model.

        Args:
            beats: Array of beat windows with shape (n_beats, 256, 1)

        Returns:
            List of classification results for each beat
        """
        if len(beats) == 0 or self.model is None:
            return []

        results = []

        if self.model_type == "ensemble":
            predictions, decisions = self.model.predict(beats, rr)
        elif self.model_type == "keras" and TENSORFLOW_AVAILABLE:
            predictions = self.model.predict(beats, verbose=0)
        elif self.model_type == "tflite" and TENSORFLOW_AVAILABLE:
            # TFLite inference
            input_details = self.model.get_input_details()[0]
            output_details = self.model.get_output_details()[0]
            predictions = []

            for beat in beats:
                beat_input = np.expand_dims(beat, axis=0).astype(np.float32)
                self.model.set_tensor(input_details["index"], beat_input)
                self.model.invoke()
                out = self.model.get_tensor(output_details["index"])[0].copy()
                predictions.append(out)
            predictions = np.array(predictions)
        else:
            return []

        # Process predictions
        for i, pred in enumerate(predictions):
            pred_idx = int(decisions[i]) if self.model_type == "ensemble" else int(np.argmax(pred))
            label = self.label_map["labels"][pred_idx]
            confidence = float(pred[pred_idx])

            results.append({
                "beat_index": i,
                "label": label,
                "class_name": get_class_name(label),
                "confidence": confidence,
                "probabilities": [float(p) for p in pred]
            })

        return results

    def compute_hrv_metrics(self,
                           r_peaks: np.ndarray,
                           fs: float = DEFAULT_SAMPLE_RATE) -> Dict:
        """
        Compute HRV metrics from R-peak intervals.

        Args:
            r_peaks: Array of R-peak sample indices
            fs: Sampling frequency in Hz

        Returns:
            Dictionary of HRV metrics
        """
        return compute_hrv_metrics(r_peaks, fs)

    def compute_risk_score(self,
                          beat_classifications: List[Dict],
                          hrv_metrics: Dict) -> Dict:
        """Compatibility field containing a descriptive fraction, never clinical risk."""
        return summarize_predictions(beat_classifications)

    def process_ecg_data(self,
                        raw_signal: np.ndarray,
                        fs: float = DEFAULT_SAMPLE_RATE,
                        enable_notch: bool = True,
                        notch_freq: float = DEFAULT_NOTCH_FREQ) -> ECGProcessingResult:
        """
        Main processing function that takes raw ECG signal and returns all processed results.

        Args:
            raw_signal: Raw ECG samples from ESP32
            fs: Sampling frequency in Hz
            enable_notch: Whether to apply notch filter
            notch_freq: Notch frequency (50.0 or 60.0 Hz)

        Returns:
            ECGProcessingResult containing all processed data
        """
        import time

        # Step 1: Preprocess signal
        filtered_signal = self.preprocess_signal(raw_signal, fs, enable_notch, notch_freq)

        # Step 2: Detect R-peaks
        r_peaks = self.detect_r_peaks(filtered_signal, fs)

        # Step 3: Extract beats
        beats, valid_peaks = self.extract_beats(filtered_signal, r_peaks, fs)

        # Step 4: Classify beats
        if self.model_type == "ensemble":
            if abs(fs - 250) > .5:
                raise ValueError("Ensemble requires 250 Hz acquisition")
            beat_classifications = self.classify_beats(beats, rr_features(valid_peaks, fs))
        else:
            beat_classifications = self.classify_beats(beats)

        for classification, peak in zip(beat_classifications, valid_peaks):
            classification["r_peak_sample_index"] = int(peak)

        # Step 5: Compute HRV metrics
        hrv_metrics = self.compute_hrv_metrics(r_peaks, fs)

        # Step 6: Extract waveforms for visualization
        waveforms = []
        if len(beats) > 0:
            waveforms = [beat.flatten() for beat in beats[:10]]  # Limit to first 10 for performance

        # Step 7: Compute risk score
        risk_score = self.compute_risk_score(beat_classifications, hrv_metrics)

        # Step 8: Calculate heart rate
        heart_rate = hrv_metrics.get("bpm")

        return ECGProcessingResult(
            filtered_signal=filtered_signal,
            r_peaks=r_peaks,
            heart_rate=heart_rate,
            hrv_metrics=hrv_metrics,
            beat_classifications=beat_classifications,
            waveforms=waveforms,
            risk_score=risk_score,
            timestamp=time.time()
        )