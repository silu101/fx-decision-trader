from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
import yaml
import joblib

from fxdt.models.train_xgb import SplitSpec, time_split, select_features
from fxdt.backtest.engine import backtest_one_pass


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def edge_policy(p: np.ndarray, edge: float) -> np.ndarray:
    pos = np.zeros_like(p, dtype=float)
    pos[p >= 0.5 + edge] = 1.0
    pos[p <= 0.5 - edge] = -1.0
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/backtest.yaml")
    ap.add_argument("--set", action="store_true")
    ap.add_argument("--min_trades", type=int, default=5)
    ap.add_argument("--max_trades", type=int, default=50)
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    df = pd.read_parquet(cfg["features"]["file"]).sort_values("timestamp").reset_index(drop=True)
    label_col = cfg["features"]["label_col"]
    drop_cols = cfg["features"]["drop_cols"]

    spec = SplitSpec(
        train_ratio=float(cfg["split"]["train_ratio"]),
        val_ratio=float(cfg["split"]["val_ratio"]),
        test_ratio=float(cfg["split"]["test_ratio"]),
    )
    _, val_df, _ = time_split(df, spec)

    model = joblib.load(cfg["backtest"]["model_path"])
    X_val, y_val, _ = select_features(val_df, label_col, drop_cols)
    p = model.predict_proba(X_val.values)[:, 1]

    spread_bps = float(cfg["backtest"]["spread_bps"])
    slippage_bps = float(cfg["backtest"]["slippage_bps"])
    bpy = int(cfg["backtest"]["bars_per_year"])

    edges = np.round(np.arange(0.00, 0.11, 0.01), 2)

    rows = []
    for e in edges:
        pos = edge_policy(p, edge=float(e))
        m = backtest_one_pass(
            timestamps=val_df["timestamp"],
            close=val_df["close"],
            pos_signal=pos,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            bars_per_year=bpy,
        )["metrics"]

        trades = int(m["trades"])
        if trades < args.min_trades or trades > args.max_trades:
            continue

        # stable objective: final equity - small turnover penalty
        score = float(m["final_equity"]) - 0.0005 * trades

        rows.append({
            "edge": float(e),
            "trades": trades,
            "score": score,
            "final_equity": float(m["final_equity"]),
            "profit_factor": float(m["profit_factor"]),
            "sharpe": float(m["sharpe"]),
            "max_drawdown": float(m["max_drawdown"]),
        })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        print("[edge] No edges met trade constraints. Try lowering min_trades.")
        return

    best = out.sort_values(["score", "final_equity"], ascending=[False, False]).head(10)
    print("\n[edge] Top 10 edges on VALIDATION:")
    print(best.to_string(index=False))

    out_path = "artifacts/reports/edge_sweep_val.parquet"
    out.to_parquet(out_path, index=False)
    print(f"\n[edge] Saved sweep -> {out_path}")

    if args.set:
        best_edge = float(best.iloc[0]["edge"])
        cfg.setdefault("policy", {})
        cfg["policy"]["edge"] = best_edge
        yaml.safe_dump(cfg, open(args.config, "w"), sort_keys=False)
        print("\n[edge] Wrote best edge to config:", best_edge)


if __name__ == "__main__":
    main()
