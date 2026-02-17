from __future__ import annotations

import numpy as np
import pandas as pd


def compute_returns(close: pd.Series) -> np.ndarray:
    # next-bar log return aligned so r[t] = log(close[t+1]/close[t])
    r = np.log(close).diff().shift(-1)
    return r.to_numpy()


def apply_costs(pos: np.ndarray, cost_bps: float) -> np.ndarray:
    """
    Cost model: pay cost_bps per 1x notional when position changes.
    - enter 0->1 : cost * 1
    - flip -1->1 : cost * 2
    """
    dpos = np.abs(np.diff(pos, prepend=0.0))
    # bps -> decimal
    cost = (cost_bps / 10000.0) * dpos
    return cost


def backtest_one_pass(
    timestamps: pd.Series,
    close: pd.Series,
    pos_signal: np.ndarray,
    spread_bps: float = 1.0,
    slippage_bps: float = 0.5,
    bars_per_year: int = 1512,
) -> dict:
    """
    No-lookahead:
      - decide position at time t from p_t
      - earn return from t->t+1 using pos_t
    """
    assert len(close) == len(pos_signal)

    r_next = compute_returns(close)  # r_next[t] uses close[t+1]/close[t]
    pos = pos_signal.copy()

    # Last bar has no next return
    pos[-1] = 0.0

    cost_bps = spread_bps + slippage_bps
    costs = apply_costs(pos, cost_bps=cost_bps)

    strat_r = pos * r_next - costs
    strat_r = np.nan_to_num(strat_r, nan=0.0)

    equity = np.exp(np.cumsum(strat_r))  # start at 1
    peak = np.maximum.accumulate(equity)
    dd = (equity / peak) - 1.0
    max_dd = float(np.min(dd))

    # Metrics
    mean_r = float(np.mean(strat_r))
    std_r = float(np.std(strat_r, ddof=1)) if len(strat_r) > 2 else 0.0
    sharpe = float((mean_r / std_r) * np.sqrt(bars_per_year)) if std_r > 0 else 0.0

    gains = strat_r[strat_r > 0].sum()
    losses = strat_r[strat_r < 0].sum()
    profit_factor = float(gains / abs(losses)) if losses < 0 else float("inf")

    trades = int(np.sum(np.abs(np.diff(pos, prepend=0.0)) > 0))

    out = {
        "trades": trades,
        "profit_factor": profit_factor,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "final_equity": float(equity[-1]),
        "mean_bar_return": mean_r,
        "cost_bps_total": float(np.sum(costs) * 10000.0),
    }

    # Also return a small time series for inspection
    curve = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, utc=True),
            "pos": pos,
            "r_next": r_next,
            "cost": costs,
            "strat_r": strat_r,
            "equity": equity,

        }
    )
    return {"metrics": out, "curve": curve}

def compute_returns_open(open_: pd.Series) -> np.ndarray:
    r = np.log(open_).diff().shift(-1)
    return r.to_numpy()
