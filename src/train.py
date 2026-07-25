"""Train the LSTM with chronological splits and early stopping."""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from model import TrendLSTM, make_windows

WINDOW = 30


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    df = pd.read_csv(f"data/{args.ticker}_features.csv", index_col=0)
    y = df.pop("target").values
    X = df.values

    n = len(X)
    i_train, i_val = int(n * 0.7), int(n * 0.85)
    scaler = StandardScaler().fit(X[:i_train])
    X = scaler.transform(X)

    Xw, yw = make_windows(X, y, WINDOW)
    off = WINDOW
    tr = slice(0, i_train - off)
    va = slice(i_train - off, i_val - off)
    te = slice(i_val - off, None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TrendLSTM(n_features=X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    def tensors(sl):
        return (torch.tensor(Xw[sl]).to(device), torch.tensor(yw[sl]).to(device))

    Xt, yt = tensors(tr)
    Xv, yv = tensors(va)
    best_val, patience, bad = float("inf"), 5, 0
    os.makedirs("models", exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()
            val_acc = ((torch.sigmoid(model(Xv)) > 0.5).float() == yv).float().mean()
        print(f"epoch {epoch+1:02d}  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")

        if val_loss < best_val:
            best_val, bad = val_loss, 0
            torch.save(model.state_dict(), f"models/{args.ticker}_lstm.pt")
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping.")
                break

    # Test evaluation
    model.load_state_dict(torch.load(f"models/{args.ticker}_lstm.pt"))
    Xte, yte = tensors(te)
    model.eval()
    with torch.no_grad():
        acc = ((torch.sigmoid(model(Xte)) > 0.5).float() == yte).float().mean()
    print(f"TEST directional accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()
