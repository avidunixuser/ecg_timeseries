from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List

import torch

from app_core.artifacts import load_joblib, load_json, load_state_dict
from app_core.config import load_config
from app_core.data import preprocess_signal
from app_core.model import ConvBiLSTMClassifier


class Predictor:
    def __init__(self, artifact_dir: str | Path):
        artifact_dir = Path(artifact_dir)
        self.cfg = load_config(artifact_dir / 'train_config.json')
        self.mlb = load_joblib(artifact_dir / 'label_binarizer.pkl')
        summary = load_json(artifact_dir / 'training_summary.json')
        self.threshold = float(os.getenv('MODEL_THRESHOLD', '0.5'))
        self.model = ConvBiLSTMClassifier(
            in_channels=int(summary['in_channels']),
            num_labels=len(self.mlb.classes_),
            conv_channels=self.cfg.conv_channels,
            lstm_hidden=self.cfg.lstm_hidden,
            lstm_layers=self.cfg.lstm_layers,
            dropout=self.cfg.dropout,
        )
        self.model = load_state_dict(self.model, artifact_dir / 'model_state.pt', map_location='cpu')
        self.model.eval()

    @torch.no_grad()
    def predict(self, signal_obj, threshold: float | None = None) -> Dict[str, object]:
        threshold = self.threshold if threshold is None else float(threshold)
        signal = preprocess_signal(signal_obj, self.cfg.window_samples)
        x = torch.from_numpy(signal[None, :, :]).float()
        logits = self.model(x)
        probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
        scores = {label: float(score) for label, score in zip(self.mlb.classes_.tolist(), probs)}
        labels = [label for label, score in scores.items() if score >= threshold]
        return {'labels': labels, 'scores': scores, 'threshold': threshold}

    @torch.no_grad()
    def predict_batch(self, signal_objects: Iterable, threshold: float | None = None) -> List[Dict[str, object]]:
        threshold = self.threshold if threshold is None else float(threshold)
        batch_signals = []
        for signal_obj in signal_objects:
            signal = preprocess_signal(signal_obj, self.cfg.window_samples)
            batch_signals.append(torch.from_numpy(signal).float())
        x = torch.stack(batch_signals, dim=0)
        logits = self.model(x)
        probs = torch.sigmoid(logits).cpu().numpy()

        outputs: List[Dict[str, object]] = []
        classes = self.mlb.classes_.tolist()
        for row in probs:
            scores = {label: float(score) for label, score in zip(classes, row.tolist())}
            labels = [label for label, score in scores.items() if score >= threshold]
            outputs.append({'labels': labels, 'scores': scores, 'threshold': threshold})
        return outputs
