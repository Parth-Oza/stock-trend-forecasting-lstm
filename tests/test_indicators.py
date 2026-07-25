import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from indicators import build_features, rsi  # noqa: E402


def fake_ohlcv(n=120, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.002, n)),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1e6, 5e6, n).astype(float),
        }
    )


def test_rsi_bounds():
    values = rsi(fake_ohlcv()["Close"]).dropna()
    assert ((values >= 0) & (values <= 100)).all()


def test_build_features_shape_and_no_nans():
    feats = build_features(fake_ohlcv())
    assert len(feats) > 0
    assert not feats.isna().any().any()
    assert "target" in feats.columns
    assert feats["target"].isin([0, 1]).all()
