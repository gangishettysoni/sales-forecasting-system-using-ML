# =============================================================================
# STEP 2 : FEATURE ENGINEERING
# Purpose : Build all the extra columns that XGBoost and LSTM need.
#
# Features we create:
#   Lag features   : sales 1 week ago, 4 weeks ago, 8 weeks ago, 13 weeks ago
#   Rolling stats  : rolling mean and std over 4, 8, 13 week windows
#   Calendar       : week-of-year, month, quarter, year
#   Holiday flag   : 1 if any US holiday falls in that week, else 0
# =============================================================================

import pandas as pd
import numpy as np
import holidays


def build_features(series: pd.Series) -> pd.DataFrame:
    """
    Input  : a DatetimeIndex weekly Series of sales values
    Output : a DataFrame with sales + all engineered features

    We shift lag/rolling features by 1 so we never use the current
    week's value to predict itself (no data leakage).
    """
    df = pd.DataFrame({"Date": series.index, "sales": series.values})
    df = df.sort_values("Date").reset_index(drop=True)

    
    df["lag_1"]  = df["sales"].shift(1)   # last week
    df["lag_4"]  = df["sales"].shift(4)   # ~1 month ago
    df["lag_8"]  = df["sales"].shift(8)   # ~2 months ago
    df["lag_13"] = df["sales"].shift(13)  # ~3 months ago

    
    df["roll_mean_4"]  = df["sales"].shift(1).rolling(4).mean()
    df["roll_std_4"]   = df["sales"].shift(1).rolling(4).std()
    df["roll_mean_8"]  = df["sales"].shift(1).rolling(8).mean()
    df["roll_std_8"]   = df["sales"].shift(1).rolling(8).std()
    df["roll_mean_13"] = df["sales"].shift(1).rolling(13).mean()

 
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["month"]        = df["Date"].dt.month
    df["quarter"]      = df["Date"].dt.quarter
    df["year"]         = df["Date"].dt.year

 
    us_hols = holidays.US()
    df["is_holiday_week"] = df["Date"].apply(
        lambda d: int(
            any((d + pd.Timedelta(days=i)) in us_hols for i in range(7))
        )
    )

   
    df = df.dropna().reset_index(drop=True)
    return df


def time_series_split(df: pd.DataFrame, val_weeks: int = 8):
    
    train = df.iloc[:-val_weeks].copy()
    val   = df.iloc[-val_weeks:].copy()
    return train, val



FEATURE_COLS = [
    "lag_1", "lag_4", "lag_8", "lag_13",
    "roll_mean_4", "roll_std_4",
    "roll_mean_8", "roll_std_8",
    "roll_mean_13",
    "week_of_year", "month", "quarter", "year",
    "is_holiday_week",
]



if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from step1_data_loader import load_raw_data, clean_and_resample, get_state_series, DATA_PATH

    raw   = load_raw_data(DATA_PATH)
    clean = clean_and_resample(raw)
    series = get_state_series(clean, "Alabama")

    feat_df = build_features(series)
    print(f"Feature DataFrame shape : {feat_df.shape}")
    print(f"Columns : {feat_df.columns.tolist()}")
    print("\nLast 5 rows :")
    print(feat_df.tail(5).to_string(index=False))

    train, val = time_series_split(feat_df, val_weeks=8)
    print(f"\nTrain rows : {len(train)}  |  Val rows : {len(val)}")
    print(f"Train ends : {train['Date'].max().date()}")
    print(f"Val starts : {val['Date'].min().date()}")
    print("\nStep 2 PASSED")
