from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


@dataclass
class Sample:
    sample_id: int
    signal: np.ndarray
    labels: List[str]
    fs_hz: int


def parse_signal(signal_obj) -> np.ndarray:
    arr = np.asarray(signal_obj, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D signal, got shape={arr.shape}")
    return arr


def crop_or_pad(signal: np.ndarray, target_len: int) -> np.ndarray:
    channels, timesteps = signal.shape
    if timesteps == target_len:
        return signal
    if timesteps > target_len:
        start = (timesteps - target_len) // 2
        return signal[:, start : start + target_len]
    out = np.zeros((channels, target_len), dtype=np.float32)
    out[:, :timesteps] = signal
    return out


def normalize_per_channel(signal: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True)
    return (signal - mean) / (std + eps)


def preprocess_signal(signal_obj, window_samples: int) -> np.ndarray:
    signal = parse_signal(signal_obj)
    signal = crop_or_pad(signal, window_samples)
    signal = normalize_per_channel(signal)
    return signal.astype(np.float32)


def fetch_split(engine: Engine, table: str, split: str) -> pd.DataFrame:
    query = text(f"""
        SELECT sample_id, split, fs_hz, signal_json, labels_json
        FROM {table}
        WHERE split = :split
        ORDER BY sample_id
    """)
    return pd.read_sql(query, engine, params={"split": split})


def rows_to_samples(df: pd.DataFrame, window_samples: int) -> List[Sample]:
    samples: List[Sample] = []
    for row in df.itertuples(index=False):
        signal = preprocess_signal(json.loads(row.signal_json), window_samples=window_samples)
        labels = json.loads(row.labels_json) if isinstance(row.labels_json, str) else row.labels_json
        if not isinstance(labels, list):
            raise ValueError("labels_json must contain a JSON array of labels")
        samples.append(Sample(sample_id=int(row.sample_id), signal=signal, labels=[str(x) for x in labels], fs_hz=int(row.fs_hz)))
    return samples


def stack_signals(signals: Iterable[np.ndarray]) -> np.ndarray:
    return np.stack(list(signals), axis=0).astype(np.float32)


def infer_in_channels(samples: List[Sample], default: int = 1) -> int:
    return int(samples[0].signal.shape[0]) if samples else default
