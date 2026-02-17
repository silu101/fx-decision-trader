from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, log_loss


def calibrate_model(model, X_val: pd.DataFrame, y_val: pd.Series, method: Literal["isotonic", "sigmoid"] = "isotonic"):
    # Wrap prefit model
    cal = CalibratedClassifierCV(model, method=method, cv="prefit")
    cal.fit(X_val.values, y_val.values)
    return cal


def eval_probs(y_true: pd.Series, p: np.ndarray) -> dict:
    # p is probability of class 1
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    return {
        "auc": float(roc_auc_score(y_true.values, p)),
        "logloss": float(log_loss(y_true.values, p)),
        "mean_p": float(np.mean(p)),
        "pos_rate": float(np.mean(y_true.values)),
    }
