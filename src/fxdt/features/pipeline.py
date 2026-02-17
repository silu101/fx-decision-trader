from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame, windows=(4, 8, 16, 32)) -> pd.DataFrame:
    """
    Deterministic feature pipeline for OHLC bars.
    Expects columns: timestamp, open, high, low, close (volume optional).
    """
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True)
    x = x.sort_values("timestamp").reset_index(drop=True)

    close = x["close"]
    high = x["high"]
    low = x["low"]
    open_ = x["open"]

    # Returns
    x["ret_1"] = np.log(close).diff()

    # Candle / range
    x["hl_range"] = (high - low) / close
    x["co_range"] = (close - open_) / open_

    # Rolling features
    for w in windows:
        x[f"ret_{w}"] = np.log(close).diff(w)
        x[f"vol_{w}"] = x["ret_1"].rolling(w).std()
        x[f"mom_{w}"] = close / close.shift(w) - 1.0
        x[f"hh_dist_{w}"] = close / high.rolling(w).max() - 1.0
        x[f"ll_dist_{w}"] = close / low.rolling(w).min() - 1.0

    # Trend proxies
    x["ema_12"] = close.ewm(span=12, adjust=False).mean()
    x["ema_48"] = close.ewm(span=48, adjust=False).mean()
    x["ema_diff"] = x["ema_12"] / x["ema_48"] - 1.0

    # RSI
    x["rsi_14"] = _rsi(close, 14)

    return x


def add_labels(x: pd.DataFrame) -> pd.DataFrame:
    """
    Direction label for next bar.
    y = 1 if next return > 0 else 0
    """
    out = x.copy()
    out["fwd_ret_1"] = np.log(out["close"]).diff().shift(-1)
    out["y_dir"] = (out["fwd_ret_1"] > 0).astype(int)
    return out
