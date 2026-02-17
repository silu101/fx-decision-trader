from __future__ import annotations

import numpy as np 
import argparse
import yaml
import pandas as pd
import joblib

from fxdt.models.train_xgb import SplitSpec, time_split, select_features
from fxdt.decision.policy import prob_edge_policy
from fxdt.backtest.engine import backtest_one_pass


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/backtest.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    feat_path = cfg["features"]["file"]
    label_col = cfg["features"]["label_col"]
    drop_cols = cfg["features"].get("drop_cols", [])

    df = pd.read_parquet(feat_path).sort_values("timestamp").reset_index(drop=True)

    spec = SplitSpec(
        train_ratio=float(cfg["split"]["train_ratio"]),
        val_ratio=float(cfg["split"]["val_ratio"]),
        test_ratio=float(cfg["split"]["test_ratio"]),
    )
    train_df, val_df, test_df = time_split(df, spec)

    mode = cfg["backtest"].get("mode", "test")
    bt_df = test_df if mode == "test" else df

    # Load trained calibrated model
    model_path = cfg["backtest"]["model_path"]
    model = joblib.load(model_path)

    # Build X for backtest
    X_bt, y_bt, feat_cols = select_features(bt_df, label_col, drop_cols)

    p = model.predict_proba(X_bt.values)[:, 1]


    pos = prob_edge_policy(p, edge=0.05)
    pos = np.roll(pos, 1)
    pos[0] = 0
    # Execute at next bar (no lookahead): signal at t -> position applied to t+1 return




    res = backtest_one_pass(
        timestamps=bt_df["timestamp"],
        close=bt_df["close"],
        pos_signal=pos,
        spread_bps=float(cfg["backtest"]["spread_bps"]),
        slippage_bps=float(cfg["backtest"]["slippage_bps"]),
        bars_per_year=int(cfg["backtest"]["bars_per_year"]),
    )

    print("[backtest] Metrics")
    for k, v in res["metrics"].items():
        print(f"  {k}: {v}")

    # Save curve (production habit)
    out_path = "artifacts/reports/backtest_curve.parquet"
    res["curve"].to_parquet(out_path, index=False)
    print(f"[backtest] Saved curve -> {out_path}")


if __name__ == "__main__":
    main()
