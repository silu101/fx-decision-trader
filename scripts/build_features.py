from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import yaml

from fxdt.features.pipeline import build_features, add_labels


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/backtest.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    raw_dir = cfg["output"]["raw_dir"]
    h4_path = os.path.join(raw_dir, cfg["output"]["filename_h4"])

    out_dir = "data/features/usdjpy"
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, "USDJPY_4h_features.parquet")

    print(f"[features] Loading {h4_path}")
    df = pd.read_parquet(h4_path)

    windows = (4, 8, 16, 32)
    x = build_features(df, windows=windows)
    x = add_labels(x)

    # Drop rows with NaNs caused by rolling/shift
    x = x.dropna().reset_index(drop=True)

    print(f"[features] Saving {len(x):,} rows -> {out_path}")
    x.to_parquet(out_path, index=False)

    print("[features] Done. Columns:")
    print(", ".join(list(x.columns)))


if __name__ == "__main__":
    main()
