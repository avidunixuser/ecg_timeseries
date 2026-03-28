from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


@dataclass
class EvalMetrics:
    macro_f1: float
    macro_auroc: float

    def as_dict(self) -> Dict[str, float]:
        return {"macro_f1": float(self.macro_f1), "macro_auroc": float(self.macro_auroc)}


def evaluate_multilabel(y_true: np.ndarray, y_scores: np.ndarray, threshold: float = 0.5) -> EvalMetrics:
    y_pred = (y_scores >= threshold).astype(int)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    class_aurocs = []
    for idx in range(y_true.shape[1]):
        if len(np.unique(y_true[:, idx])) < 2:
            continue
        class_aurocs.append(roc_auc_score(y_true[:, idx], y_scores[:, idx]))
    macro_auroc = float(np.mean(class_aurocs)) if class_aurocs else float('nan')
    return EvalMetrics(macro_f1=float(macro_f1), macro_auroc=float(macro_auroc))
