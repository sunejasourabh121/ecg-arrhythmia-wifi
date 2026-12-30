"""Optional five-seed CNN+RR inference; saved validation thresholds only."""
from pathlib import Path
import json
import numpy as np

DEFAULT_ENSEMBLE_DIR = Path(__file__).resolve().parents[2] / 'artifacts/kaggle_360790979/ensemble'
SEEDS = [42, 142, 242, 342, 442]


def rr_features(peaks, fs=250.0):
    """Training contract: complete-window peaks, up to eight prior intervals."""
    peaks = np.asarray(peaks)
    if not np.isfinite(fs) or fs <= 0 or np.any(np.diff(peaks) <= 0):
        raise ValueError('RR features require increasing peaks and positive sample rate')
    rr = np.diff(peaks) / fs
    out = np.zeros((len(peaks), 3), np.float32)
    for i in range(len(peaks)):
        hist = rr[max(0, i-8):i] if i else rr[:1]
        local = max(float(np.mean(hist)), .2) if len(hist) else .8
        prev = rr[i-1] if i else local
        following = rr[i] if i < len(rr) else local
        out[i] = [np.clip(prev/local,0,3), np.clip(following/local,0,3), np.clip(local,.3,2)]
    return out


class EnsemblePredictor:
    def __init__(self, models, thresholds):
        self.models = models
        self.thresholds = np.asarray(thresholds, dtype=np.float32)
        if len(models) != 5 or self.thresholds.shape != (5,) or not np.all(np.isfinite(self.thresholds)) or np.any(self.thresholds <= 0):
            raise ValueError('Expected five models and five positive thresholds')

    @classmethod
    def load(cls, directory=DEFAULT_ENSEMBLE_DIR):
        directory = Path(directory)
        config = json.loads((directory/'ensemble_config.json').read_text())
        if config['seeds'] != SEEDS or config['architecture'] != 'cnn_rr' or config['threshold_tuning'] != 'DS1 validation only':
            raise ValueError('Unsupported ensemble configuration')
        import tensorflow as tf
        models = []
        for seed in SEEDS:
            model = tf.keras.models.load_model(directory/f'seed_{seed}.keras', compile=False, safe_mode=True)
            shapes = {t.name.split(':')[0]: tuple(t.shape[1:]) for t in model.inputs}
            if shapes != {'ecg_input': (256,1), 'rr_input': (3,)} or tuple(model.output_shape[1:]) != (5,):
                raise ValueError('Incompatible CNN+RR model inputs or output')
            models.append(model)
        return cls(models, config['thresholds'])

    def predict(self, beats, rr):
        beats, rr = np.asarray(beats, np.float32), np.asarray(rr, np.float32)
        if beats.shape != (len(beats),256,1) or rr.shape != (len(beats),3) or not np.all(np.isfinite(beats)) or not np.all(np.isfinite(rr)):
            raise ValueError('Invalid waveform or RR input')
        probabilities = []
        for model in self.models:
            p = np.asarray(model({'ecg_input': beats, 'rr_input': rr}, training=False))
            if p.shape != (len(beats),5) or not np.all(np.isfinite(p)) or np.any(p < 0) or not np.allclose(p.sum(1),1,atol=1e-4):
                raise ValueError('Invalid model probabilities')
            probabilities.append(p)
        mean = np.mean(probabilities, axis=0)
        return mean, np.argmax(mean / self.thresholds, axis=1)
