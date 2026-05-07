# =============================================================================
# STEP 6 : LSTM MODEL (Deep Learning)
# Purpose : Use a Long Short-Term Memory neural network to learn patterns
#           in the weekly sales sequence.
#
# How LSTM works here:
#   - We take a sliding window of the last LOOKBACK weeks as input.
#   - The LSTM learns what patterns in those weeks predict the next week.
#   - We scale data to [0,1] first — neural networks train much better
#     on small numbers.
#   - Walk-forward forecasting: predict one week, append it, predict next.
# =============================================================================

import os
import numpy as np
import pandas as pd


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
tf.get_logger().setLevel("ERROR")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler


LOOKBACK = 13   # use last 13 weeks (about 3 months) as the input window


def _make_sequences(values: np.ndarray, lookback: int):
    
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback: i])
        y.append(values[i])
    return np.array(X), np.array(y)


def train_lstm(series: pd.Series, val_weeks: int = 8):
    
    values = series.values.reshape(-1, 1)

    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(values).flatten()

    
    train_scaled = scaled[: len(scaled) - val_weeks]
    val_context  = scaled[len(scaled) - val_weeks - LOOKBACK :]  # includes lookback context

    X_train, y_train = _make_sequences(train_scaled, LOOKBACK)
    X_val,   y_val   = _make_sequences(val_context,  LOOKBACK)

    
    X_train = X_train.reshape(-1, LOOKBACK, 1)
    X_val   = X_val.reshape(-1, LOOKBACK, 1)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(LOOKBACK, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    early_stop = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0,
    )


    preds_scaled = model.predict(X_val, verbose=0).flatten()
    preds        = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    actuals      = scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()

    val_index     = series.index[-val_weeks:]
    forecast_vals = pd.Series(preds, index=val_index)
    rmse          = float(np.sqrt(np.mean((preds - actuals) ** 2)))
    return forecast_vals, rmse, model, scaler


def forecast_future_lstm(series: pd.Series, model, scaler, horizon: int = 8):
    
    values = series.values.reshape(-1, 1)
    scaled = scaler.transform(values).flatten()

    
    window = list(scaled[-LOOKBACK:])

    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(weeks=1),
        periods=horizon,
        freq="W-SUN",
    )

    predictions = []
    for _ in range(horizon):
        x           = np.array(window[-LOOKBACK:]).reshape(1, LOOKBACK, 1)
        pred_scaled = model.predict(x, verbose=0)[0][0]
        pred_actual = float(scaler.inverse_transform([[pred_scaled]])[0][0])
        predictions.append(pred_actual)
        window.append(pred_scaled)   # use prediction as next input

    return pd.Series(predictions, index=future_dates)



if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from step1_data_loader import load_raw_data, clean_and_resample, get_state_series, DATA_PATH

    raw    = load_raw_data(DATA_PATH)
    clean  = clean_and_resample(raw)
    series = get_state_series(clean, "Alabama")

    print("Training LSTM on Alabama ...")
    fc, rmse, model, scaler = train_lstm(series, val_weeks=8)
    print(f"  Validation RMSE : {rmse:,.0f}")
    print(f"  Forecast (val period):\n{fc.round(0)}")

    print("\nGenerating 8-week future forecast ...")
    future = forecast_future_lstm(series, model, scaler, horizon=8)
    print(future.round(0))
    print("\nStep 6 (LSTM) PASSED")
