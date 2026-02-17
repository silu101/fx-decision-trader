from __future__ import annotations

import argparse
import time
import yaml
import numpy as np
import pandas as pd
import joblib

from fxdt.models.train_xgb import train_xgb, select_features
from fxdt.models.calibrate import calibrate_model
from fxdt.backtest.engine import backtest_one_pass


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def edge_policy(p: np.ndarray, edge: float) -> np.ndarray:
    pos = np.zeros_like(p, dtype=float)
    pos[p >= 0.5 + edge] = 1.0
    pos[p <= 0.5 - edge] = -1.0
    return pos


def shift_execution(pos: np.ndarray) -> np.ndarray:
    """No-lookahead execution: signal at t applied to return t->t+1."""
    pos2 = np.roll(pos, 1)
    pos2[0] = 0.0
    return pos2


def tune_edge_on_val(
    model,
    val_df: pd.DataFrame,
    label_col: str,
    drop_cols: list[str],
    spread_bps: float,
    slippage_bps: float,
    bars_per_year: int,
    edges: np.ndarray,
    min_trades: int,
    max_trades: int,
    turnover_penalty: float,
) -> tuple[float, pd.DataFrame]:
    Xv, yv, _ = select_features(val_df, label_col, drop_cols)
    p = model.predict_proba(Xv.values)[:, 1]

    rows = []
    for e in edges:
        pos = edge_policy(p, float(e))
        pos = shift_execution(pos)

        m = backtest_one_pass(
            timestamps=val_df["timestamp"],
            close=val_df["close"],
            pos_signal=pos,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            bars_per_year=bars_per_year,
        )["metrics"]

        trades = int(m["trades"])
        if trades < min_trades or trades > max_trades:
            continue

        score = float(m["final_equity"]) - turnover_penalty * trades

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
        # fallback: pick a conservative edge if nothing meets constraints
        return 0.05, out

    best = out.sort_values(["score", "final_equity"], ascending=[False, False]).iloc[0]
    return float(best["edge"]), out


def walkforward_indices(n: int, train: int, val: int, test: int, step: int):
    """
    Rolling windows:
      train: [i, i+train)
      val:   [i+train, i+train+val)
      test:  [i+train+val, i+train+val+test)
    """
    i = 0
    while i + train + val + test <= n:
        tr0 = i
        tr1 = i + train
        va1 = tr1 + val
        te1 = va1 + test
        yield tr0, tr1, va1, te1
        i += step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/backtest.yaml")
    ap.add_argument("--train_bars", type=int, default=1200)
    ap.add_argument("--val_bars", type=int, default=300)
    ap.add_argument("--test_bars", type=int, default=300)
    ap.add_argument("--step", type=int, default=300)

    ap.add_argument("--edges_from", type=float, default=0.00)
    ap.add_argument("--edges_to", type=float, default=0.20)
    ap.add_argument("--edges_step", type=float, default=0.01)

    ap.add_argument("--min_trades", type=int, default=10)
    ap.add_argument("--max_trades", type=int, default=400)
    ap.add_argument("--turnover_penalty", type=float, default=0.0002)  # penalty per trade

    args = ap.parse_args()

    cfg = load_yaml(args.config)
    df = pd.read_parquet(cfg["features"]["file"]).sort_values("timestamp").reset_index(drop=True)

    label_col = cfg["features"]["label_col"]
    drop_cols = cfg["features"]["drop_cols"]

    params = cfg["model"]["params"]
    cal_method = cfg["calibration"]["method"]

    spread_bps = float(cfg["backtest"]["spread_bps"])
    slippage_bps = float(cfg["backtest"]["slippage_bps"])
    bpy = int(cfg["backtest"]["bars_per_year"])

    edges = np.round(np.arange(args.edges_from, args.edges_to + 1e-12, args.edges_step), 4)

    n = len(df)
    fold_rows = []
    curve_parts = []
    sweep_parts = []

    t0 = time.time()
    for fold, (tr0, tr1, va1, te1) in enumerate(
        walkforward_indices(n, args.train_bars, args.val_bars, args.test_bars, args.step),
        start=1
    ):
        train_df = df.iloc[tr0:tr1].copy()
        val_df = df.iloc[tr1:va1].copy()
        test_df = df.iloc[va1:te1].copy()

        # Train base model
        base_model, _ = train_xgb(train_df, params, label_col, drop_cols)

        # Calibrate on validation window (prefit calibration)
        X_cal, y_cal, _ = select_features(val_df, label_col, drop_cols)
        cal = calibrate_model(base_model, X_cal, y_cal, method=cal_method)

        # Tune edge on validation using delayed execution
        best_edge, sweep = tune_edge_on_val(
            model=cal,
            val_df=val_df,
            label_col=label_col,
            drop_cols=drop_cols,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            bars_per_year=bpy,
            edges=edges,
            min_trades=args.min_trades,
            max_trades=args.max_trades,
            turnover_penalty=args.turnover_penalty,
        )
        if len(sweep) > 0:
            sweep = sweep.copy()
            sweep["fold"] = fold
            sweep["train_range"] = f"{tr0}:{tr1}"
            sweep["val_range"] = f"{tr1}:{va1}"
            sweep_parts.append(sweep)

        # Predict on test, apply policy + delayed execution
        X_te, y_te, _ = select_features(test_df, label_col, drop_cols)
        p_te = cal.predict_proba(X_te.values)[:, 1]
        pos = edge_policy(p_te, best_edge)
        pos = shift_execution(pos)

        res = backtest_one_pass(
            timestamps=test_df["timestamp"],
            close=test_df["close"],
            pos_signal=pos,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            bars_per_year=bpy,
        )

        m = res["metrics"]
        m = dict(m)
        m["fold"] = fold
        m["best_edge"] = float(best_edge)
        m["train_range"] = f"{tr0}:{tr1}"
        m["val_range"] = f"{tr1}:{va1}"
        m["test_range"] = f"{va1}:{te1}"
        fold_rows.append(m)

        curve = res["curve"].copy()
        curve["fold"] = fold
        curve["best_edge"] = float(best_edge)
        curve_parts.append(curve)

        print(
            f"[wf] fold={fold} edge={best_edge:.3f} trades={m['trades']} "
            f"eq={m['final_equity']:.4f} sharpe={m['sharpe']:.2f} pf={m['profit_factor']:.2f}"
        )

    folds = pd.DataFrame(fold_rows)
    curve_all = pd.concat(curve_parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)

    # Chain equity across folds by compounding strat_r (each fold's curve starts at 1)
    curve_all["chain_equity"] = np.exp(np.cumsum(curve_all["strat_r"].to_numpy()))

    out_metrics = "artifacts/reports/wf_metrics.parquet"
    out_curve = "artifacts/reports/wf_curve.parquet"
    folds.to_parquet(out_metrics, index=False)
    curve_all.to_parquet(out_curve, index=False)

    if len(sweep_parts) > 0:
        out_sweep = "artifacts/reports/wf_edge_sweeps.parquet"
        pd.concat(sweep_parts, ignore_index=True).to_parquet(out_sweep, index=False)
        print(f"[wf] Saved edge sweeps -> {out_sweep}")

    print(f"\n[wf] Saved metrics -> {out_metrics}")
    print(f"[wf] Saved curve   -> {out_curve}")

    print("\n[wf] Summary (per fold):")
    cols = ["final_equity", "sharpe", "profit_factor", "max_drawdown", "trades", "best_edge"]
    print(folds[cols].describe().to_string())

    elapsed = time.time() - t0
    print(f"\n[wf] Done in {elapsed:.1f}s. folds={len(folds)}")


if __name__ == "__main__":
    main()
