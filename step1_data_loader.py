# =============================================================================
# STEP 1 : DATA LOADER
# Purpose : Read the Excel file, clean it, and convert irregular dates into
#           a proper weekly time-series for every state.
# =============================================================================

import pandas as pd
import numpy as np


DATA_PATH = "C:/Users/91939/Downloads/Forecasting Case- Study.xlsx"


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Read the Excel file and do basic type fixes."""
    df = pd.read_excel(filepath)
    df["Date"]  = pd.to_datetime(df["Date"])
    df["Total"] = pd.to_numeric(df["Total"], errors="coerce")
    return df


def clean_and_resample(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.dropna(subset=["Total"]).copy()
    df = df[["State", "Date", "Total"]].sort_values(["State", "Date"])

    weekly_list = []

    for state, group in df.groupby("State"):
       
        ts = group.set_index("Date")["Total"]

        
        ts_weekly = ts.resample("W-SUN").mean()

        
        ts_weekly = ts_weekly.interpolate(method="linear")

      
        ts_weekly = ts_weekly.bfill().ffill()

        
        frame = ts_weekly.reset_index()
        frame.columns = ["Date", "Sales"]
        frame["State"] = state
        weekly_list.append(frame)

    clean_df = pd.concat(weekly_list, ignore_index=True)
    clean_df = clean_df[["State", "Date", "Sales"]].sort_values(["State", "Date"])
    clean_df = clean_df.reset_index(drop=True)
    return clean_df


def get_state_series(clean_df: pd.DataFrame, state: str) -> pd.Series:
    
    subset = clean_df[clean_df["State"] == state].copy()
    series = subset.set_index("Date")["Sales"].sort_index()
    return series



if __name__ == "__main__":
    print("Loading raw data ...")
    raw = load_raw_data(DATA_PATH)
    print(f"  Raw shape : {raw.shape}")
    print(f"  Columns   : {raw.columns.tolist()}")
    print(f"  Date range: {raw['Date'].min().date()} to {raw['Date'].max().date()}")
    print(f"  States    : {raw['State'].nunique()}")
    print(f"  Nulls     : {raw.isnull().sum().to_dict()}")

    print("\nCleaning and resampling to weekly ...")
    clean = clean_and_resample(raw)
    print(f"  Clean shape : {clean.shape}")
    print(f"  Weeks/state : {clean.groupby('State').size().mean():.0f} avg")
    print("\nSample (Alabama) :")
    print(get_state_series(clean, "Alabama").head(10))
    print("\nStep 1 PASSED")
