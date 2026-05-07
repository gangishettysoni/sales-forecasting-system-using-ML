# =============================================================================
# run.py  —  MASTER ENTRY POINT
#
# This single file runs the ENTIRE forecasting pipeline from start to finish.
#
# What it does, in order:
#   1. Loads and cleans the Excel data
#   2. Resamples to weekly frequency per state
#   3. Builds features (lags, rolling stats, calendar, holidays)
#   4. Trains ARIMA, Prophet, XGBoost, LSTM on every state
#   5. Compares RMSE and picks the best model per state
#   6. Generates 8-week future forecasts using the best model
#   7. Saves results to outputs/
#   8. Starts the Flask API so you can query forecasts via browser
#
# HOW TO RUN:
#   Open a terminal in this folder and type:
#       py run.py
#
# After training finishes, open your browser at:
#   http://127.0.0.1:5000
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import numpy as np
import pandas as pd
from collections import Counter


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


from step1_data_loader      import load_raw_data, clean_and_resample, get_state_series, DATA_PATH
from step2_feature_engineering import build_features, time_series_split, FEATURE_COLS
from step3_model_sarima     import train_arima,   forecast_future_arima
from step4_model_prophet    import train_prophet,  forecast_future_prophet
from step5_model_xgboost    import train_xgboost,  forecast_future_xgboost
from step6_model_lstm       import train_lstm,     forecast_future_lstm

OUTPUT_DIR = "outputs"
VAL_WEEKS  = 8
HORIZON    = 8



def train_phase():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "=" * 65)
    print("  PHASE 1 : TRAINING ALL MODELS FOR ALL STATES")
    print("=" * 65)


    print("\n[Step 1] Loading Excel data ...")
    raw      = load_raw_data(DATA_PATH)
    clean_df = clean_and_resample(raw)
    states   = sorted(clean_df["State"].unique())
    print(f"  Data loaded. {len(states)} states, weekly series ready.")

    comparison_rows = []
    forecast_rows   = []
    best_model_map  = {}


    for idx, state in enumerate(states, 1):
        print(f"\n[{idx:02d}/{len(states)}]  STATE: {state}")
        print("-" * 45)
        series = get_state_series(clean_df, state)

        rmse_scores   = {}
        arima_order   = (1, 1, 1)
        xgb_model_obj = None
        lstm_model_obj = None
        lstm_scaler    = None

        
        try:
            _, rmse, arima_order = train_arima(series, VAL_WEEKS)
            rmse_scores["ARIMA"] = rmse
            print(f"  ARIMA    RMSE : {rmse:>18,.0f}")
        except Exception as err:
            print(f"  ARIMA    FAILED : {err}")
            rmse_scores["ARIMA"] = np.inf

        
        try:
            _, rmse, _ = train_prophet(series, VAL_WEEKS)
            rmse_scores["Prophet"] = rmse
            print(f"  Prophet  RMSE : {rmse:>18,.0f}")
        except Exception as err:
            print(f"  Prophet  FAILED : {err}")
            rmse_scores["Prophet"] = np.inf

        
        try:
            _, rmse, xgb_model_obj, _ = train_xgboost(series, VAL_WEEKS)
            rmse_scores["XGBoost"] = rmse
            print(f"  XGBoost  RMSE : {rmse:>18,.0f}")
        except Exception as err:
            print(f"  XGBoost  FAILED : {err}")
            rmse_scores["XGBoost"] = np.inf

        
        try:
            _, rmse, lstm_model_obj, lstm_scaler = train_lstm(series, VAL_WEEKS)
            rmse_scores["LSTM"] = rmse
            print(f"  LSTM     RMSE : {rmse:>18,.0f}")
        except Exception as err:
            print(f"  LSTM     FAILED : {err}")
            rmse_scores["LSTM"] = np.inf

        
        best_model            = min(rmse_scores, key=rmse_scores.get)
        best_model_map[state] = best_model
        print(f"\n  ★  BEST MODEL : {best_model}  "
              f"(RMSE = {rmse_scores[best_model]:,.0f})")

        
        comparison_rows.append({
            "State":      state,
            "ARIMA":      None if rmse_scores["ARIMA"]   == np.inf else round(rmse_scores["ARIMA"],   0),
            "Prophet":    None if rmse_scores["Prophet"] == np.inf else round(rmse_scores["Prophet"], 0),
            "XGBoost":    None if rmse_scores["XGBoost"] == np.inf else round(rmse_scores["XGBoost"], 0),
            "LSTM":       None if rmse_scores["LSTM"]    == np.inf else round(rmse_scores["LSTM"],    0),
            "Best_Model": best_model,
        })

        
        try:
            if best_model == "ARIMA":
                future_fc = forecast_future_arima(series, arima_order, HORIZON)

            elif best_model == "Prophet":
                future_fc = forecast_future_prophet(series, HORIZON)

            elif best_model == "XGBoost":
                future_fc = forecast_future_xgboost(series, xgb_model_obj, HORIZON)

            else:  # LSTM
                future_fc = forecast_future_lstm(series, lstm_model_obj, lstm_scaler, HORIZON)

            for date, value in zip(future_fc.index, future_fc.values):
                forecast_rows.append({
                    "State":      state,
                    "Week":       date.strftime("%Y-%m-%d"),
                    "Forecast":   round(float(value), 2),
                    "Model_Used": best_model,
                })

        except Exception as err:
            print(f"  Future forecast FAILED : {err}")

    
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv", index=False)

    forecast_df = pd.DataFrame(forecast_rows)
    forecast_df.to_csv(f"{OUTPUT_DIR}/forecasts.csv", index=False)

    with open(f"{OUTPUT_DIR}/best_model_map.json", "w") as f:
        json.dump(best_model_map, f, indent=2)

    
    print("\n\n" + "=" * 65)
    print("  TRAINING COMPLETE — SUMMARY")
    print("=" * 65)
    print(comparison_df.to_string(index=False))

    wins = Counter(best_model_map.values())
    print("\nModel win counts across all states:")
    for model, count in wins.most_common():
        bar = "█" * count
        print(f"  {model:<10} {bar}  ({count})")

    print(f"\nFiles saved in '{OUTPUT_DIR}/' folder:")
    print("  forecasts.csv        — 8-week predictions per state")
    print("  model_comparison.csv — RMSE of every model per state")
    print("  best_model_map.json  — winning model per state")

    return forecast_df, comparison_df


def api_phase():
    print("\n" + "=" * 65)
    print("  PHASE 2 : STARTING REST API")
    print("=" * 65)
    print("  Open your browser and go to:")
    print("  http://127.0.0.1:5000")
    print("\n  Available endpoints:")
    print("  /                    -> API info")
    print("  /health              -> health check")
    print("  /states              -> list all states")
    print("  /forecast/Alabama    -> 8-week forecast for Alabama")
    print("  /forecast/Texas      -> 8-week forecast for Texas")
    print("  /forecast/all        -> forecasts for all states")
    print("  /models              -> which model won per state")
    print("  /comparison          -> full RMSE comparison table")
    print("\n  Press Ctrl+C to stop the API.")
    print("=" * 65 + "\n")

  
    from app import app
    app.run(debug=False, host="0.0.0.0", port=5000)


if __name__ == "__main__":
    print("=" * 65)
    print("  END-TO-END SALES FORECASTING SYSTEM")
    print("  Dataset : Beverages sales across 43 US states")
    print("  Models  : ARIMA, Prophet, XGBoost, LSTM")
    print("=" * 65)

 
    forecasts_exist = os.path.exists(f"{OUTPUT_DIR}/forecasts.csv")

    if forecasts_exist:
        print("\nExisting training outputs found in outputs/ folder.")
        answer = input("Re-train all models? (y/n, default=n): ").strip().lower()
        if answer == "y":
            train_phase()
        else:
            print("Skipping training. Using existing outputs.")
    else:
        print("\nNo existing outputs found. Starting training now ...")
        print("This will take several minutes (ARIMA grid search + LSTM training).")
        train_phase()

    
    api_phase()
