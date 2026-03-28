from __future__ import annotations

import os
from fastapi import FastAPI, HTTPException

from app_core.inference import Predictor
from app_core.schema import PredictBatchRequest, PredictBatchResponse, PredictRequest, PredictResponse


ARTIFACT_DIR = os.getenv('ARTIFACT_DIR', './runs/exp1/artifacts')
app = FastAPI(title='Time-Series Inference API', version='1.1.0')
_predictor = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        if not os.path.exists(ARTIFACT_DIR):
            raise FileNotFoundError(f'Artifact directory not found: {ARTIFACT_DIR}')
        _predictor = Predictor(ARTIFACT_DIR)
    return _predictor


@app.get('/health')
def health() -> dict:
    return {'status': 'ok'}


@app.post('/predict', response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        predictor = get_predictor()
        result = predictor.predict(request.signal, threshold=request.threshold)
        return PredictResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f'Prediction failed: {exc}') from exc


@app.post('/predict-batch', response_model=PredictBatchResponse)
def predict_batch(request: PredictBatchRequest) -> PredictBatchResponse:
    try:
        predictor = get_predictor()
        thresholds = {item.threshold for item in request.items}
        if len(thresholds) > 1:
            raise ValueError('All items in a batch must use the same threshold')
        threshold = next(iter(thresholds))
        results = predictor.predict_batch([item.signal for item in request.items], threshold=threshold)
        return PredictBatchResponse(predictions=[PredictResponse(**row) for row in results])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f'Batch prediction failed: {exc}') from exc
