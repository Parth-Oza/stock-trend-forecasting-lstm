"""Visual backtest: model signals vs buy-and-hold, saved to plots/."""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from model import TrendLSTM, make_windows

WINDOW = 30


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    df = pd.read_csv(f"data/{args.ticker}_features.csv", index_col=0, parse_dates=True)
    rets = df["return_1d"].shift(-1)  # next-day return realized by the signal
    y = df.pop("target").values
    X = df.values

    n = len(X)
    i_train, i_val = int(n * 0.7), int(n * 0.85)
    X = StandardScaler().fit(X[:i_train]).transform(X)
    Xw, yw = make_windows(X, y, WINDOW)

    model = TrendLSTM(n_features=X.shape[1])
    model.load_state_dict(torch.load(f"models/{args.ticker}_lstm.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        proba = torch.sigmoid(model(torch.tensor(Xw))).numpy()

    idx = df.index[WINDOW:]
    test_mask = np.arange(len(proba)) >= (i_val - WINDOW)
    sig = (proba > args.threshold).astype(int)[test_mask]
    r = rets.values[WINDOW:][test_mask]
    r = np.nan_to_num(r)

    strat = np.cumprod(1 + sig * r)
    hold = np.cumprod(1 + r)
    dates = idx[test_mask]

    os.makedirs("plots", exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates, hold, label="Buy & Hold", alpha=0.8)
    ax.plot(dates, strat, label=f"LSTM signal (thr={args.threshold})", alpha=0.9)
    ax.set_title(f"{args.ticker} — backtest, test period")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    fig.tight_layout()
    out = f"plots/{args.ticker}_backtest.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out} | strategy={strat[-1]:.3f}x  hold={hold[-1]:.3f}x")


if __name__ == "__main__":
    main()
