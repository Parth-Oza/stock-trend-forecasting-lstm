"""LSTM directional classifier."""
from __future__ import annotations

import torch
from torch import nn


class TrendLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)  # logits


def make_windows(X, y, window: int = 30):
    """Build sliding windows: (n, window, features) -> next-day labels."""
    import numpy as np

    xs, ys = [], []
    for i in range(window, len(X)):
        xs.append(X[i - window : i])
        ys.append(y[i])
    return np.asarray(xs, dtype="float32"), np.asarray(ys, dtype="float32")
