"""Technical indicator feature engineering (15+ indicators)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0):
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper, lower = mid + num_std * std, mid - num_std * std
    pct_b = (close - lower) / (upper - lower)
    return upper, lower, pct_b


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df must have columns: Open, High, Low, Close, Volume."""
    out = pd.DataFrame(index=df.index)
    close, vol = df["Close"], df["Volume"]

    out["return_1d"] = close.pct_change()
    out["rsi_14"] = rsi(close)
    out["macd"], out["macd_signal"], out["macd_hist"] = macd(close)
    out["bb_upper"], out["bb_lower"], out["bb_pct_b"] = bollinger(close)
    for w in (10, 20, 50):
        out[f"sma_{w}"] = close.rolling(w).mean() / close - 1
    out["ema_12"] = close.ewm(span=12, adjust=False).mean() / close - 1
    out["ema_26"] = close.ewm(span=26, adjust=False).mean() / close - 1
    out["roc_5"] = close.pct_change(5)
    out["volatility_20"] = out["return_1d"].rolling(20).std()
    out["volume_z"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()

    # Target: next-day direction
    out["target"] = (close.shift(-1) > close).astype(int)
    return out.dropna()
