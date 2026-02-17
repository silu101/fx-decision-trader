from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
import yaml
import joblib

from fxdt.models.train_xgb import SplitSpec, time_split, select_features
from fxdt.decision.policy import prob_threshold_policy
from fxdt.backtest.engine import backtest_one_pass


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/backtest.yaml")
    ap.add_argument("--set", action="store_true")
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
    train_df, val_df, test_df = time_split(df, spec)

    model = joblib.load(cfg["backtest"]["model_path"])

    X_val, y_val, _ = select_features(val_df, label_col, drop_cols)
    p_val = model.predict_proba(X_val.values)[:, 1]

    spread_bps = float(cfg["backtest"]["spread_bps"])
    slippage_bps = float(cfg["backtest"]["slippage_bps"])
    bpy = int(cfg["backtest"]["bars_per_year"])

    # 🔥 Better grids (focus near 0.5)
    long_grid = np.round(np.arange(0.50, 0.60, 0.01), 2)
    short_grid = np.round(np.arange(0.40, 0.50, 0.01), 2)

    rows = []

    for lt in long_grid:
        for st in short_grid:
            if st >= lt:
                continue

            pos = prob_threshold_policy(p_val, long_th=float(lt), short_th=float(st))

            res = backtest_one_pass(
                timestamps=val_df["timestamp"],
                close=val_df["close"],
                pos_signal=pos,
                spread_bps=spread_bps,
                slippage_bps=slippage_bps,
                bars_per_year=bpy,
            )["metrics"]

            trades = res["trades"]

            # ✅ Constraints
            if trades < 5 or trades > 50:
                continue

            # 🔥 Objective (more stable than Sharpe)
            score = res["final_equity"] - 0.0005 * trades

            rows.append(
                {
                    "long_th": float(lt),
                    "short_th": float(st),
                    "trades": trades,
                    "score": score,
                    "final_equity": res["final_equity"],
                    "sharpe": res["sharpe"],
                    "profit_factor": res["profit_factor"],
                }
            )

    out = pd.DataFrame(rows)

    if len(out) == 0:
        print("[tune] No valid thresholds found (constraints too strict)")
        return

    best = out.sort_values("score", ascending=False).head(10)

    print("\n[tune] Top 10 (robust objective):")
    print(best.to_string(index=False))

    out.to_parquet("artifacts/reports/threshold_sweep_val.parquet", index=False)

    best_row = best.iloc[0]

    if args.set:
        cfg["policy"]["long_threshold"] = float(best_row["long_th"])
        cfg["policy"]["short_threshold"] = float(best_row["short_th"])
        yaml.safe_dump(cfg, open(args.config, "w"), sort_keys=False)
        print("\n[tune] Updated config:", cfg["policy"])


if __name__ == "__main__":
    main()
