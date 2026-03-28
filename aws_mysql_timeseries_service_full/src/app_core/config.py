from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    mysql_table: str = "timeseries_samples"
    window_samples: int = 4096
    batch_size: int = 64
    num_workers: int = 2
    conv_channels: int = 64
    lstm_hidden: int = 128
    lstm_layers: int = 1
    dropout: float = 0.2
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    epochs: int = 20
    seed: int = 42


def save_config(cfg: TrainConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')


def load_config(path: str | Path) -> TrainConfig:
    return TrainConfig(**json.loads(Path(path).read_text(encoding='utf-8')))
