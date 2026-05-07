# =============================================================================
# STEP 5 : XGBOOST MODEL
# Purpose : Treat forecasting as a supervised regression problem.
#           We use the lag + rolling + calendar features from Step 2.
#
# Walk-forward forecasting:
#   To predict week N+1, we use actual values up to week N.
#   To predict week N+2, we use actual values up to week N and our
#   predicted value for N+1 as the lag.  This is the correct way to
#   do multi-step forecasting without leaking future data.
# =============================================================================

import numpy as np
import pandas as pd
import holidays
from xgboost import XGBRegressor

from step2_feature_engineering import build_features, time_series_split, FEATURE_COLS


def train_xgboost(series: pd.Series, val_weeks: int = 8):
    
    feat_df = build_features(series)
    train_df, val_df = time_series_split(feat_df, val_weeks=val_weeks)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["sales"]
    X_val   = val_df[FEATURE_COLS]
    y_val   = val_df["sales"]

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    preds         = model.predict(X_val)
    forecast_vals = pd.Series(preds, index=val_df["Date"].values)
    rmse          = float(np.sqrt(np.mean((preds - y_val.values) ** 2)))
    return forecast_vals, rmse, model, feat_df


def forecast_future_xgboost(series: pd.Series, model, horizon: int = 8):
    
    us_hols      = holidays.US()
    extended     = series.copy()

    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(weeks=1),
        periods=horizon,
        freq="W-SUN",
    )

    predictions = []
    for future_date in future_dates:
        
        temp_feat = build_features(extended)
        last_row  = temp_feat.iloc[[-1]][FEATURE_COLS].copy()

        
        last_row["week_of_year"] = future_date.isocalendar()[1]
        last_row["month"]        = future_date.month
        last_row["quarter"]      = (future_date.month - 1) // 3 + 1
        last_row["year"]         = future_date.year
        last_row["is_holiday_week"] = int(
            any((future_date + pd.Timedelta(days=i)) in us_hols for i in range(7))
        )

        pred = float(model.predict(last_row)[0])
        predictions.append(pred)

        
        new_row  = pd.Series([pred], index=[future_date])
        extended = pd.concat([extended, new_row])

    return pd.Series(predictions, index=future_dates)



if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from step1_data_loader import load_raw_data, clean_and_resample, get_state_series, DATA_PATH

    raw    = load_raw_data(DATA_PATH)
    clean  = clean_and_resample(raw)
    series = get_state_series(clean, "Alabama")

    print("Training XGBoost on Alabama ...")
    fc, rmse, model, feat_df = train_xgboost(series, val_weeks=8)
    print(f"  Validation RMSE : {rmse:,.0f}")
    print(f"  Forecast (val period):\n{fc.round(0)}")

    print("\nGenerating 8-week future forecast ...")
    future = forecast_future_xgboost(series, model, horizon=8)
    print(future.round(0))
    print("\nStep 5 (XGBoost) PASSED")
