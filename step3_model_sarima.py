# =============================================================================
# STEP 3 : ARIMA MODEL  (with seasonal dummy via Fourier terms)
# Purpose : Train a stable ARIMA model on weekly sales data.
#
# Why not full SARIMA(p,d,q)(P,D,Q,52)?
#   With only ~256 weekly observations, fitting a seasonal ARIMA with
#   period=52 is numerically unstable and often explodes.
#   Instead we use ARIMA(p,d,q) and add month dummies as exogenous
#   variables to capture seasonality — this is the standard production approach.
#
# Grid search over p in [0,1,2], d in [0,1], q in [0,1,2].
# Pick the config with the lowest AIC.
# =============================================================================

import warnings
import itertools
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def _make_month_dummies(index: pd.DatetimeIndex) -> pd.DataFrame:
    
    months = pd.get_dummies(index.month, prefix="m", drop_first=True)
    months.index = index
    
    for col in [f"m_{i}" for i in range(2, 13)]:
        if col not in months.columns:
            months[col] = 0
    months = months[[f"m_{i}" for i in range(2, 13)]]
    return months.astype(float)


def _fit_arima(series, exog, order):
    
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ARIMA(series, exog=exog, order=order).fit()
            return result.aic
    except Exception:
        return np.inf


def train_arima(series: pd.Series, val_weeks: int = 8):
    
    train = series.iloc[:-val_weeks]
    val   = series.iloc[-val_weeks:]

    train_exog = _make_month_dummies(train.index)
    val_exog   = _make_month_dummies(val.index)

    best_aic   = np.inf
    best_order = (1, 1, 1)

    for order in itertools.product([0, 1, 2], [0, 1], [0, 1, 2]):
        aic = _fit_arima(train, train_exog, order)
        if aic < best_aic:
            best_aic   = aic
            best_order = order

    print(f"    ARIMA best order={best_order}, AIC={best_aic:.1f}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(train, exog=train_exog, order=best_order).fit()

    forecast_vals = fitted.forecast(steps=val_weeks, exog=val_exog)
    forecast_vals.index = val.index

    rmse = float(np.sqrt(np.mean((forecast_vals.values - val.values) ** 2)))
    return forecast_vals, rmse, best_order


def forecast_future_arima(series: pd.Series, best_order, horizon: int = 8):
    
    full_exog = _make_month_dummies(series.index)

    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(weeks=1),
        periods=horizon,
        freq="W-SUN",
    )
    future_exog = _make_month_dummies(future_dates)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(series, exog=full_exog, order=best_order).fit()

    forecast_vals = fitted.forecast(steps=horizon, exog=future_exog)
    forecast_vals.index = future_dates
    return forecast_vals



if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from step1_data_loader import load_raw_data, clean_and_resample, get_state_series, DATA_PATH

    raw    = load_raw_data(DATA_PATH)
    clean  = clean_and_resample(raw)
    series = get_state_series(clean, "Alabama")

    print("Training ARIMA on Alabama ...")
    fc, rmse, best_order = train_arima(series, val_weeks=8)
    print(f"  Validation RMSE : {rmse:,.0f}")
    print(f"  Forecast (val period):\n{fc.round(0)}")

    print("\nGenerating 8-week future forecast ...")
    future = forecast_future_arima(series, best_order, horizon=8)
    print(future.round(0))
    print("\nStep 3 (ARIMA) PASSED")
