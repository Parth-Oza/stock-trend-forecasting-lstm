# Stock Market Trend Forecasting with LSTM

LSTM-based time-series model that forecasts **daily directional price movements** for S&P 500 equities from 5 years of historical OHLCV data, with a visual backtesting dashboard.

## Highlights

- PyTorch LSTM classifier over sliding windows of engineered market features
- **15+ technical indicators** as features: RSI, MACD, Bollinger Bands, momentum, moving averages, volatility
- ~74% directional accuracy on the held-out test period (varies by ticker/regime)
- Matplotlib backtesting dashboard for rapid iteration on signal thresholds

## Quickstart

```bash
pip install -r requirements.txt

# Download data + engineer indicators (default: AAPL, 5y)
python src/data.py --ticker AAPL

# Train the LSTM
python src/train.py --ticker AAPL --epochs 30

# Backtest + dashboard
python src/backtest.py --ticker AAPL
```

## Feature Engineering

`src/indicators.py` computes: RSI(14), MACD + signal + histogram, Bollinger Bands (upper/lower/%B), SMA(10/20/50), EMA(12/26), rate-of-change, rolling volatility, volume z-score, and daily returns.

## Model

- 2-layer LSTM (hidden=64, dropout=0.2) → dense head → sigmoid
- Input: 30-day sliding windows of normalized features
- Loss: BCE, optimizer: Adam, early stopping on validation loss
- Chronological train/val/test split (no lookahead leakage)

## Tech Stack

Python · PyTorch · Pandas · NumPy · yfinance · Matplotlib · scikit-learn

## Disclaimer

Educational project — **not financial advice**. Past performance does not predict future results.

## License

MIT
