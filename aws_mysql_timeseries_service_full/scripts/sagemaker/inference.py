from __future__ import annotations

import io
import json
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from app_core.inference import Predictor


# Native SageMaker inference handler.
# SageMaker PyTorch-compatible serving containers look for these hooks:
# model_fn, input_fn, predict_fn, output_fn.


def _extract_model_artifact(model_dir: str | Path) -> Path:
    model_dir = Path(model_dir)
    model_tar = model_dir / 'model.tar.gz'
    if model_tar.exists():
        extract_dir = model_dir / 'extracted'
        if not extract_dir.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(model_tar, 'r:gz') as tar:
                tar.extractall(path=extract_dir)
        return extract_dir
    return model_dir


def model_fn(model_dir: str):
    artifact_root = _extract_model_artifact(model_dir)
    return Predictor(artifact_root)


def input_fn(request_body: bytes | str, request_content_type: str) -> Dict[str, Any]:
    if request_content_type != 'application/json':
        raise ValueError(f'Unsupported content type: {request_content_type}')
    if isinstance(request_body, bytes):
        request_body = request_body.decode('utf-8')
    payload = json.loads(request_body)
    if not isinstance(payload, dict):
        raise ValueError('Expected top-level JSON object')
    return payload


def predict_fn(input_data: Dict[str, Any], model: Predictor) -> Dict[str, Any]:
    if 'items' in input_data:
        items = input_data['items']
        if not isinstance(items, list) or not items:
            raise ValueError('items must be a non-empty list')
        thresholds = {float(item.get('threshold', os.getenv('MODEL_THRESHOLD', '0.5'))) for item in items}
        if len(thresholds) > 1:
            raise ValueError('All items must use the same threshold')
        threshold = next(iter(thresholds))
        predictions = model.predict_batch([item['signal'] for item in items], threshold=threshold)
        return {'predictions': predictions}

    signal = input_data['signal']
    threshold = float(input_data.get('threshold', os.getenv('MODEL_THRESHOLD', '0.5')))
    return model.predict(signal, threshold=threshold)


def output_fn(prediction: Dict[str, Any], accept: str) -> tuple[str, str]:
    if accept not in ('application/json', '*/*'):
        raise ValueError(f'Unsupported accept type: {accept}')
    return json.dumps(prediction), 'application/json'
