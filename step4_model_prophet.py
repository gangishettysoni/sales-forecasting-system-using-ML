# =============================================================================
# STEP 4 : FACEBOOK PROPHET MODEL
# Purpose : Train Prophet on weekly sales data.
#
# Prophet is designed for business time series.  It automatically handles:
#   - Trend (linear or logistic growth)
#   - Yearly seasonality
#   - US public holidays
#   - Missing data
#
# We use multiplicative seasonality because sales tend to scale with the
# overall trend level (bigger trend = bigger seasonal swings).
# =============================================================================

import logging
import numpy as np
import pandas as pd


logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

from prophet import Prophet


def train_prophet(series: pd.Series, val_weeks: int = 8):
    
    train = series.iloc[:-val_weeks]
    val   = series.iloc[-val_weeks:]

    
    train_df = pd.DataFrame({"ds": train.index, "y": train.values})

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,   # data is already weekly aggregated
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,  # controls how flexible the trend is
    )
    model.add_country_holidays(country_name="US")
    model.fit(train_df)


    future_df = pd.DataFrame({"ds": val.index})
    pred_df   = model.predict(future_df)

    forecast_vals = pd.Series(pred_df["yhat"].values, index=val.index)
    rmse = float(np.sqrt(np.mean((forecast_vals.values - val.values) ** 2)))
    return forecast_vals, rmse, model


def forecast_future_prophet(series: pd.Series, horizon: int = 8):
    """
    Refit Prophet on the full series and forecast horizon weeks ahead.
    """
    full_df = pd.DataFrame({"ds": series.index, "y": series.values})

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,
    )
    model.add_country_holidays(country_name="US")
    model.fit(full_df)

    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(weeks=1),
        periods=horizon,
        freq="W-SUN",
    )
    future_df = pd.DataFrame({"ds": future_dates})
    pred_df   = model.predict(future_df)

    forecast_vals = pd.Series(pred_df["yhat"].values, index=future_dates)
    return forecast_vals



if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from step1_data_loader import load_raw_data, clean_and_resample, get_state_series, DATA_PATH

    raw    = load_raw_data(DATA_PATH)
    clean  = clean_and_resample(raw)
    series = get_state_series(clean, "Alabama")

    print("Training Prophet on Alabama ...")
    fc, rmse, model = train_prophet(series, val_weeks=8)
    print(f"  Validation RMSE : {rmse:,.0f}")
    print(f"  Forecast (val period):\n{fc.round(0)}")

    print("\nGenerating 8-week future forecast ...")
    future = forecast_future_prophet(series, horizon=8)
    print(future.round(0))
    print("\nStep 4 (Prophet) PASSED")
