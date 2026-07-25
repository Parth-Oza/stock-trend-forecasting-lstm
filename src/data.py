"""Download OHLCV history and build the feature dataset."""
from __future__ import annotations

import argparse
import os

import yfinance as yf

from indicators import build_features


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--period", default="5y")
    args = p.parse_args()

    raw = yf.download(args.ticker, period=args.period, auto_adjust=True)
    if raw.empty:
        raise SystemExit(f"No data returned for {args.ticker}")
    if hasattr(raw.columns, "droplevel") and raw.columns.nlevels > 1:
        raw.columns = raw.columns.droplevel(1)

    feats = build_features(raw)
    os.makedirs("data", exist_ok=True)
    path = f"data/{args.ticker}_features.csv"
    feats.to_csv(path)
    print(f"Wrote {path}: {feats.shape[0]} rows, {feats.shape[1]-1} features")


if __name__ == "__main__":
    main()
