from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from app_core.artifacts import load_joblib, load_json, load_state_dict
from app_core.config import load_config
from app_core.data import fetch_split, rows_to_samples, stack_signals
from app_core.db import mysql_engine_from_env
from app_core.metrics import evaluate_multilabel
from app_core.model import ConvBiLSTMClassifier
from app_core.train_utils import get_device, make_loader, predict_proba


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Test saved time-series model')
    parser.add_argument('--run-dir', required=True, type=str)
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test'])
    parser.add_argument('--threshold', type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = Path(args.run_dir) / 'artifacts'
    cfg = load_config(artifact_dir / 'train_config.json')
    mlb = load_joblib(artifact_dir / 'label_binarizer.pkl')
    summary = load_json(artifact_dir / 'training_summary.json')

    engine = mysql_engine_from_env()
    test_df = fetch_split(engine, cfg.mysql_table, args.split)
    test_samples = rows_to_samples(test_df, cfg.window_samples)
    x_test = stack_signals(sample.signal for sample in test_samples)
    y_test = mlb.transform([sample.labels for sample in test_samples]).astype(np.float32)
    loader = make_loader(x_test, y_test, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    device = get_device(prefer_gpu=False)
    model = ConvBiLSTMClassifier(in_channels=int(summary['in_channels']), num_labels=y_test.shape[1], conv_channels=cfg.conv_channels, lstm_hidden=cfg.lstm_hidden, lstm_layers=cfg.lstm_layers, dropout=cfg.dropout)
    model = load_state_dict(model, artifact_dir / 'model_state.pt', map_location=str(device)).to(device)
    scores = predict_proba(model, loader, device)
    metrics = evaluate_multilabel(y_test, scores, threshold=args.threshold)
    print({'split': args.split, **metrics.as_dict(), 'threshold': args.threshold})


if __name__ == '__main__':
    main()
