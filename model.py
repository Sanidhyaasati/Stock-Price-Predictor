# ============================================================
# model.py  –  Build & Train LSTM using Keras
# ============================================================

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout


# -----------------------------------------------------------
# 1. BUILD MODEL
# -----------------------------------------------------------
def build_lstm_model(lookback=60):
    """
    Simple 2-layer LSTM model.
    lookback = number of past timesteps as input.
    """
    model = Sequential([
        # First LSTM layer – learns patterns from sequences
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),                        # prevent overfitting

        # Second LSTM layer
        LSTM(32, return_sequences=False),
        Dropout(0.2),

        # Output – single value (next day price, scaled)
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


# -----------------------------------------------------------
# 2. TRAIN MODEL
# -----------------------------------------------------------
def train_model(model, X, y, epochs=10, batch_size=32):
    """
    Split data → train → return trained model + history.
    Uses 80% train / 20% validation split.
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False   # shuffle=False keeps time order
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0                            # silent – Streamlit shows its own progress
    )
    return model, history, X_val, y_val


# -----------------------------------------------------------
# 3. EVALUATE MODEL
# -----------------------------------------------------------
def evaluate_model(model, X_val, y_val, scaler):
    """
    Predict on validation set and return RMSE, MAE,
    plus actual & predicted prices (inverse-scaled to $).
    """
    preds_scaled = model.predict(X_val, verbose=0)

    # Inverse transform back to real price
    preds  = scaler.inverse_transform(preds_scaled)
    actual = scaler.inverse_transform(y_val.reshape(-1, 1))

    rmse = round(np.sqrt(mean_squared_error(actual, preds)), 2)
    mae  = round(mean_absolute_error(actual, preds), 2)

    return actual.flatten(), preds.flatten(), rmse, mae


# -----------------------------------------------------------
# 4. PREDICT FUTURE PRICES
# -----------------------------------------------------------
def predict_future(model, last_sequence, scaler, days=30):
    """
    Given the last `lookback` days, predict the next `days` prices.
    last_sequence shape: (lookback, 1) – already scaled
    """
    predictions = []
    seq = last_sequence.copy()              # don't mutate original

    for _ in range(days):
        inp = seq.reshape(1, len(seq), 1)
        pred = model.predict(inp, verbose=0)[0, 0]
        predictions.append(pred)
        seq = np.append(seq[1:], [[pred]], axis=0)   # slide window

    # Inverse scale → real prices
    predictions = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    ).flatten()

    return predictions
