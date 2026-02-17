from __future__ import annotations

import argparse
import time
import yaml
import pandas as pd

from fxdt.models.train_xgb import SplitSpec, time_split, train_xgb, select_features
from fxdt.models.calibrate import calibrate_model, eval_probs
from fxdt.models.registry import ModelArtifact, save_artifact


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

    print(f"[train] Loading features: {feat_path}")
    df = pd.read_parquet(feat_path).sort_values("timestamp").reset_index(drop=True)

    spec = SplitSpec(
        train_ratio=float(cfg["split"]["train_ratio"]),
        val_ratio=float(cfg["split"]["val_ratio"]),
        test_ratio=float(cfg["split"]["test_ratio"]),
    )
    train_df, val_df, test_df = time_split(df, spec)
    print(f"[train] Split sizes: train={len(train_df):,} val={len(val_df):,} test={len(test_df):,}")

    params = cfg["model"]["params"]
    model, feat_cols = train_xgb(train_df, params, label_col, drop_cols)

    # Evaluate raw model on val
    X_val, y_val, _ = select_features(val_df, label_col, drop_cols)
    p_val_raw = model.predict_proba(X_val.values)[:, 1]
    metrics_raw = eval_probs(y_val, p_val_raw)
    print(f"[train] Raw val metrics: {metrics_raw}")

    # Calibrate
    method = cfg["calibration"]["method"]
    cal = calibrate_model(model, X_val, y_val, method=method)

    p_val_cal = cal.predict_proba(X_val.values)[:, 1]
    metrics_cal = eval_probs(y_val, p_val_cal)
    print(f"[train] Calibrated({method}) val metrics: {metrics_cal}")

    # Evaluate calibrated on test
    X_test, y_test, _ = select_features(test_df, label_col, drop_cols)
    p_test = cal.predict_proba(X_test.values)[:, 1]
    metrics_test = eval_probs(y_test, p_test)
    print(f"[train] Calibrated test metrics: {metrics_test}")

    # Save artifact
    run_id = time.strftime("%Y%m%d_%H%M%S")
    name = f"xgb_cal_{method}_{run_id}"
    out_dir = cfg["artifacts"]["model_dir"]

    artifact = ModelArtifact(
        model_type="xgb_calibrated",
        feature_cols=feat_cols,
        metrics={"val_raw": metrics_raw, "val_cal": metrics_cal, "test": metrics_test},
        config=cfg,
    )
    path = save_artifact(out_dir, name, cal, artifact)
    print(f"[train] Saved model: {path}")


if __name__ == "__main__":
    main()
