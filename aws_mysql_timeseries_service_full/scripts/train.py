from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from torch import nn

from app_core.artifacts import ensure_dir, save_joblib, save_json, save_state_dict
from app_core.config import TrainConfig, save_config
from app_core.data import fetch_split, rows_to_samples, stack_signals, infer_in_channels
from app_core.db import mysql_engine_from_env
from app_core.metrics import evaluate_multilabel
from app_core.model import ConvBiLSTMClassifier
from app_core.train_utils import get_device, make_loader, predict_proba, set_seed, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train multi-label time-series model')
    parser.add_argument('--run-dir', required=True, type=str)
    parser.add_argument('--window-samples', type=int, default=4096)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(window_samples=args.window_samples, batch_size=args.batch_size, epochs=args.epochs, learning_rate=args.learning_rate, weight_decay=args.weight_decay, num_workers=args.num_workers, seed=args.seed)


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    run_dir = Path(args.run_dir)
    artifact_dir = ensure_dir(run_dir / 'artifacts')

    set_seed(cfg.seed)
    engine = mysql_engine_from_env()
    train_df = fetch_split(engine, cfg.mysql_table, 'train')
    val_df = fetch_split(engine, cfg.mysql_table, 'val')
    train_samples = rows_to_samples(train_df, cfg.window_samples)
    val_samples = rows_to_samples(val_df, cfg.window_samples)

    x_train = stack_signals(sample.signal for sample in train_samples)
    x_val = stack_signals(sample.signal for sample in val_samples)
    mlb = MultiLabelBinarizer()
    y_train = mlb.fit_transform([sample.labels for sample in train_samples]).astype(np.float32)
    y_val = mlb.transform([sample.labels for sample in val_samples]).astype(np.float32)

    in_channels = infer_in_channels(train_samples)
    train_loader = make_loader(x_train, y_train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = make_loader(x_val, y_val, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    device = get_device(prefer_gpu=True)
    model = ConvBiLSTMClassifier(in_channels=in_channels, num_labels=y_train.shape[1], conv_channels=cfg.conv_channels, lstm_hidden=cfg.lstm_hidden, lstm_layers=cfg.lstm_layers, dropout=cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    best_f1 = -1.0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_scores = predict_proba(model, val_loader, device)
        val_metrics = evaluate_multilabel(y_val, val_scores, threshold=0.5)
        row = {'epoch': epoch, 'train_loss': train_loss, **val_metrics.as_dict()}
        history.append(row)
        if val_metrics.macro_f1 > best_f1:
            best_f1 = val_metrics.macro_f1
            save_state_dict(model, artifact_dir / 'model_state.pt')
        print(row)

    save_joblib(mlb, artifact_dir / 'label_binarizer.pkl')
    save_config(cfg, artifact_dir / 'train_config.json')
    save_json({'best_macro_f1': best_f1, 'in_channels': in_channels, 'history': history}, artifact_dir / 'training_summary.json')


if __name__ == '__main__':
    main()
