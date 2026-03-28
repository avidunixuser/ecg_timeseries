from __future__ import annotations

import argparse
from pathlib import Path

import torch

from app_core.artifacts import load_json, load_state_dict
from app_core.config import load_config
from app_core.model import ConvBiLSTMClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export model to TorchScript for CPU inference')
    parser.add_argument('--run-dir', required=True, type=str)
    parser.add_argument('--out', required=True, type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = Path(args.run_dir) / 'artifacts'
    cfg = load_config(artifact_dir / 'train_config.json')
    summary = load_json(artifact_dir / 'training_summary.json')
    state = torch.load(artifact_dir / 'model_state.pt', map_location='cpu')
    num_labels = state['head.1.weight'].shape[0]
    model = ConvBiLSTMClassifier(in_channels=int(summary['in_channels']), num_labels=num_labels, conv_channels=cfg.conv_channels, lstm_hidden=cfg.lstm_hidden, lstm_layers=cfg.lstm_layers, dropout=cfg.dropout)
    model = load_state_dict(model, artifact_dir / 'model_state.pt', map_location='cpu')
    model.eval()
    example = torch.zeros((1, int(summary['in_channels']), cfg.window_samples), dtype=torch.float32)
    ts_model = torch.jit.trace(model, example)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts_model.save(str(out_path))
    print({'torchscript_path': str(out_path)})


if __name__ == '__main__':
    main()
