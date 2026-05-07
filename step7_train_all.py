# =============================================================================
# STEP 7 : TRAIN ALL MODELS FOR ALL STATES
# Purpose : Loop over every state, train all 4 models, compare RMSE,
#           pick the best model, generate 8-week future forecasts,
#           and save everything to CSV files.
#
# Output files:
#   outputs/model_comparison.csv  — RMSE of each model per state
#   outputs/forecasts.csv         — 8-week future predictions per state
#   outputs/best_model_map.json   — which model won for each state
# =============================================================================

import warnings
warnings.filterwarnings("ignore")
import os
import json
import numpy as np
import pandas as pd

from step1_data_loader       import load_raw_data, clean_and_resample, get_state_series, DATA_PATH
from step3_model_sarima      import train_arima, forecast_future_arima
from step4_model_prophet     import train_prophet, forecast_future_prophet
from step5_model_xgboost     import train_xgboost, forecast_future_xgboost
from step6_model_lstm        import train_lstm, forecast_future_lstm

OUTPUT_DIR = "outputs"
VAL_WEEKS  = 8
HORIZON    = 8


def run_all_states():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  FORECASTING PIPELINE — ALL STATES")
    print("=" * 60)

    print("\nStep 1: Loading and cleaning data ...")
    raw      = load_raw_data(DATA_PATH)
    clean_df = clean_and_resample(raw)
    states   = sorted(clean_df["State"].unique())
    print(f"  {len(states)} states ready.\n")

    comparison_rows = []
    forecast_rows   = []
    best_model_map  = {}

    for idx, state in enumerate(states, 1):
        print(f"[{idx:02d}/{len(states)}] Processing: {state}")
        series = get_state_series(clean_df, state)

        rmse_scores   = {}
        arima_params  = {}
        xgb_model_obj = None
        lstm_obj      = {}

        
        try:
            _, rmse, best_order = train_arima(series, VAL_WEEKS)
            rmse_scores["ARIMA"]   = rmse
            arima_params["order"]  = best_order
            print(f"    ARIMA  RMSE: {rmse:>15,.0f}")
        except Exception as e:
            print(f"    ARIMA  FAILED: {e}")
            rmse_scores["ARIMA"]  = np.inf
            arima_params["order"] = (1, 1, 1)

        
        try:
            _, rmse, _ = train_prophet(series, VAL_WEEKS)
            rmse_scores["Prophet"] = rmse
            print(f"    Prophet RMSE: {rmse:>14,.0f}")
        except Exception as e:
            print(f"    Prophet FAILED: {e}")
            rmse_scores["Prophet"] = np.inf

        
        try:
            _, rmse, xgb_model_obj, _ = train_xgboost(series, VAL_WEEKS)
            rmse_scores["XGBoost"] = rmse
            print(f"    XGBoost RMSE: {rmse:>14,.0f}")
        except Exception as e:
            print(f"    XGBoost FAILED: {e}")
            rmse_scores["XGBoost"] = np.inf

       
        try:
            _, rmse, lstm_model, scaler = train_lstm(series, VAL_WEEKS)
            rmse_scores["LSTM"]  = rmse
            lstm_obj["model"]    = lstm_model
            lstm_obj["scaler"]   = scaler
            print(f"    LSTM   RMSE: {rmse:>15,.0f}")
        except Exception as e:
            print(f"    LSTM   FAILED: {e}")
            rmse_scores["LSTM"] = np.inf

        
        best_model = min(rmse_scores, key=rmse_scores.get)
        best_model_map[state] = best_model
        print(f"    >> WINNER: {best_model}  (RMSE={rmse_scores[best_model]:,.0f})\n")

        
        comparison_rows.append({
            "State":      state,
            "ARIMA":      round(rmse_scores["ARIMA"],   0) if rmse_scores["ARIMA"]   != np.inf else None,
            "Prophet":    round(rmse_scores["Prophet"], 0) if rmse_scores["Prophet"] != np.inf else None,
            "XGBoost":    round(rmse_scores["XGBoost"], 0) if rmse_scores["XGBoost"] != np.inf else None,
            "LSTM":       round(rmse_scores["LSTM"],    0) if rmse_scores["LSTM"]    != np.inf else None,
            "Best_Model": best_model,
        })

        
        try:
            if best_model == "ARIMA":
                future_fc = forecast_future_arima(series, arima_params["order"], HORIZON)

            elif best_model == "Prophet":
                future_fc = forecast_future_prophet(series, HORIZON)

            elif best_model == "XGBoost":
                future_fc = forecast_future_xgboost(series, xgb_model_obj, HORIZON)

            else:  
                future_fc = forecast_future_lstm(
                    series, lstm_obj["model"], lstm_obj["scaler"], HORIZON
                )

            for date, value in zip(future_fc.index, future_fc.values):
                forecast_rows.append({
                    "State":      state,
                    "Week":       date.strftime("%Y-%m-%d"),
                    "Forecast":   round(float(value), 2),
                    "Model_Used": best_model,
                })

        except Exception as e:
            print(f"    Future forecast FAILED for {state}: {e}")

    
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv", index=False)
    print(f"Saved: {OUTPUT_DIR}/model_comparison.csv")

    forecast_df = pd.DataFrame(forecast_rows)
    forecast_df.to_csv(f"{OUTPUT_DIR}/forecasts.csv", index=False)
    print(f"Saved: {OUTPUT_DIR}/forecasts.csv")

    with open(f"{OUTPUT_DIR}/best_model_map.json", "w") as f:
        json.dump(best_model_map, f, indent=2)
    print(f"Saved: {OUTPUT_DIR}/best_model_map.json")

    
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    print(comparison_df.to_string(index=False))

    from collections import Counter
    wins = Counter(best_model_map.values())
    print("\nModel win counts:")
    for model, count in wins.most_common():
        print(f"  {model}: {count} states")

    return forecast_df, comparison_df


if __name__ == "__main__":
    forecast_df, comparison_df = run_all_states()
    print("\nStep 7 COMPLETE — All models trained and forecasts saved.")
