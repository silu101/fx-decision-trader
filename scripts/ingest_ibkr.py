from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import yaml

from fxdt.data.ibkr_provider import IBKRConfig, IBKRProvider
from fxdt.data.resample import resample_ohlc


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

    ib_cfg = IBKRConfig(
        host=cfg["ibkr"]["host"],
        port=int(cfg["ibkr"]["port"]),
        client_id=int(cfg["ibkr"]["client_id"]),
    )

    symbol = cfg["market"]["symbol"]
    duration = cfg["market"]["duration"]
    bar_size = cfg["market"]["ingest_bar_size"]
    what_to_show = cfg["market"].get("what_to_show", "MIDPOINT")
    use_rth = bool(cfg["market"].get("use_rth", False))

    raw_dir = cfg["output"]["raw_dir"]
    ensure_dir(raw_dir)

    hourly_path = os.path.join(raw_dir, cfg["output"]["filename_hourly"])
    h4_path = os.path.join(raw_dir, cfg["output"]["filename_h4"])

    provider = IBKRProvider(ib_cfg)
    try:
        print(f"[ingest] Fetching {symbol} {bar_size} for {duration} from IBKR...")
        df_1h = provider.fetch_fx_bars(
            pair=symbol,
            duration=duration,
            bar_size=bar_size,
            what_to_show=what_to_show,
            use_rth=use_rth,
        )
    finally:
        provider.disconnect()

    print(f"[ingest] Got {len(df_1h):,} rows. Saving hourly -> {hourly_path}")
    df_1h.to_parquet(hourly_path, index=False)

    rule = cfg["resample"]["rule"]
    label = cfg["resample"].get("label", "right")
    closed = cfg["resample"].get("closed", "right")

    df_h4 = resample_ohlc(df_1h, rule=rule, label=label, closed=closed)
    print(f"[ingest] Resampled to {rule}: {len(df_h4):,} rows. Saving -> {h4_path}")
    df_h4.to_parquet(h4_path, index=False)

    print("[ingest] Done.")
    print(df_h4.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
