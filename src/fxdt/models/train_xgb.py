from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


@dataclass(frozen=True)
class SplitSpec:
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


def time_split(df: pd.DataFrame, spec: SplitSpec) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    n_train = int(n * spec.train_ratio)
    n_val = int(n * spec.val_ratio)
    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train:n_train + n_val].copy()
    test = df.iloc[n_train + n_val:].copy()
    return train, val, test


def select_features(df: pd.DataFrame, label_col: str, drop_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    y = df[label_col].astype(int)
    X = df.drop(columns=[label_col] + drop_cols, errors="ignore")
    feat_cols = list(X.columns)
    return X, y, feat_cols


def train_xgb(
    train_df: pd.DataFrame,
    params: Dict,
    label_col: str,
    drop_cols: List[str],
) -> Tuple[XGBClassifier, List[str]]:
    X_train, y_train, feat_cols = select_features(train_df, label_col, drop_cols)

    model = XGBClassifier(
        **params,
        eval_metric="logloss",
        n_jobs=4,
        tree_method="hist",
    )
    model.fit(X_train.values, y_train.values)
    return model, feat_cols
