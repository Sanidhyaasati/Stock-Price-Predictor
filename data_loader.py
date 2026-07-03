# ============================================================
# data_loader.py  –  Fetch stock data + EDA helper functions
# ============================================================

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# -----------------------------------------------------------
# 1. FETCH DATA
# -----------------------------------------------------------
def fetch_stock_data(ticker, start, end):
    """Download historical OHLCV data from Yahoo Finance."""
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df.dropna(inplace=True)
    return df


# -----------------------------------------------------------
# 2. EDA STATS  (simple summary the UI will show)
# -----------------------------------------------------------
def get_eda_stats(df):
    """Return basic EDA metrics as a dict."""
    close = df["Close"].squeeze()          # make sure it's a Series
    stats = {
        "Total Days"       : len(df),
        "Start Price ($)"  : round(float(close.iloc[0]), 2),
        "End Price ($)"    : round(float(close.iloc[-1]), 2),
        "Min Price ($)"    : round(float(close.min()), 2),
        "Max Price ($)"    : round(float(close.max()), 2),
        "Avg Price ($)"    : round(float(close.mean()), 2),
        "Std Dev ($)"      : round(float(close.std()), 2),
        "Overall Return %" : round(
            (float(close.iloc[-1]) - float(close.iloc[0])) / float(close.iloc[0]) * 100, 2
        ),
    }
    return stats


# -----------------------------------------------------------
# 3. ADD TECHNICAL INDICATORS  (for richer EDA charts)
# -----------------------------------------------------------
def add_indicators(df):
    """Add Moving Averages and Daily Return columns."""
    df = df.copy()
    close = df["Close"].squeeze()
    df["MA20"]         = close.rolling(20).mean()
    df["MA50"]         = close.rolling(50).mean()
    df["Daily Return"] = close.pct_change() * 100   # in %
    return df


# -----------------------------------------------------------
# 4. PREPARE DATA FOR LSTM
# -----------------------------------------------------------
def prepare_lstm_data(df, lookback=60):
    """
    Scale closing prices & create (X, y) sequences.
    lookback = how many past days the model looks at.
    Returns X, y, scaler  (scaler needed to inverse-transform predictions)
    """
    close = df["Close"].values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback : i, 0])
        y.append(scaled[i, 0])

    X = np.array(X)
    y = np.array(y)

    # LSTM expects shape: (samples, timesteps, features)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    return X, y, scaler
