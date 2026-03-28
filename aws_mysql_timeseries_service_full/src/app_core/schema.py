from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Dict, List, Union


SignalType = Union[List[float], List[List[float]]]


class PredictRequest(BaseModel):
    fs_hz: int = Field(..., description="Sampling rate in Hz")
    signal: SignalType = Field(..., description="Single-lead 1D list or multi-lead 2D list")
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    labels: List[str]
    scores: Dict[str, float]
    threshold: float


class PredictBatchRequest(BaseModel):
    items: List[PredictRequest] = Field(..., min_length=1, description="Batch of prediction requests")


class PredictBatchResponse(BaseModel):
    predictions: List[PredictResponse]
