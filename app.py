
# STEP 8 : FLASK REST API
# File   : app.py

# Purpose : Serve the 8-week forecasts via HTTP endpoints so any frontend,
#           dashboard, or external system can consume the predictions.

# HOW TO RUN:
#   1. First run step7_train_all.py  (trains models, saves outputs/)
#   2. Then run:  py app.py
#   3. Open browser at:  http://127.0.0.1:5000

# ENDPOINTS:
#   GET /                            -> welcome message
#   GET /health                      -> API health check
#   GET /states                      -> list all 43 states
#   GET /forecast/<state>            -> 8-week forecast for one state
#   GET /forecast/<state>?weeks=4    -> custom number of weeks (1-8)
#   GET /models                      -> which model won per state
#   GET /comparison                  -> full RMSE table for all states
#   GET /forecast/all                -> forecasts for every state at once
# =============================================================================

import os
import json
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

OUTPUT_DIR = "outputs"




def _load_forecasts():
    path = os.path.join(OUTPUT_DIR, "forecasts.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def _load_comparison():
    path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def _load_best_map():
    path = os.path.join(OUTPUT_DIR, "best_model_map.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _not_trained():
    return jsonify({
        "error": "No forecast data found.",
        "fix":   "Run  py step7_train_all.py  first, then restart the API."
    }), 404




@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "service":   "Sales Forecasting API",
        "version":   "1.0",
        "endpoints": [
            "GET /health",
            "GET /states",
            "GET /forecast/<state>",
            "GET /forecast/<state>?weeks=N",
            "GET /forecast/all",
            "GET /models",
            "GET /comparison",
        ]
    })


@app.route("/health", methods=["GET"])
def health():
    df = _load_forecasts()
    if df is None:
        return jsonify({"status": "degraded", "reason": "outputs not found"}), 503
    return jsonify({
        "status":  "ok",
        "states":  int(df["State"].nunique()),
        "records": len(df),
    })


@app.route("/states", methods=["GET"])
def list_states():
    df = _load_forecasts()
    if df is None:
        return _not_trained()
    states = sorted(df["State"].unique().tolist())
    return jsonify({"total": len(states), "states": states})


@app.route("/forecast/all", methods=["GET"])
def forecast_all():
    df = _load_forecasts()
    if df is None:
        return _not_trained()

    result = {}
    for state, group in df.groupby("State"):
        result[state] = {
            "model_used": group["Model_Used"].iloc[0],
            "forecast":   group[["Week", "Forecast"]].to_dict(orient="records"),
        }
    return jsonify({"total_states": len(result), "data": result})


@app.route("/forecast/<string:state>", methods=["GET"])
def forecast_state(state):
    df = _load_forecasts()
    if df is None:
        return _not_trained()

 
    state_map = {s.lower(): s for s in df["State"].unique()}
    matched   = state_map.get(state.strip().lower())

    if not matched:
        return jsonify({
            "error":            f"State '{state}' not found.",
            "available_states": sorted(state_map.values()),
        }), 404

    weeks = request.args.get("weeks", default=8, type=int)
    weeks = max(1, min(weeks, 8))   # clamp between 1 and 8

    rows = df[df["State"] == matched].head(weeks)

    return jsonify({
        "state":      matched,
        "model_used": rows["Model_Used"].iloc[0],
        "weeks":      len(rows),
        "forecast":   rows[["Week", "Forecast"]].to_dict(orient="records"),
    })


@app.route("/models", methods=["GET"])
def best_models():
    best_map = _load_best_map()
    if best_map is None:
        return _not_trained()

    from collections import Counter
    counts = Counter(best_map.values())

    return jsonify({
        "model_wins":           dict(counts),
        "best_model_per_state": best_map,
    })


@app.route("/comparison", methods=["GET"])
def comparison():
    df = _load_comparison()
    if df is None:
        return _not_trained()

    
    df = df.replace([np.inf, -np.inf], None)
    df = df.where(pd.notnull(df), None)

    return jsonify({
        "columns": list(df.columns),
        "rows":    df.to_dict(orient="records"),
    })




if __name__ == "__main__":
    print("=" * 55)
    print("  Sales Forecasting REST API")
    print("  http://127.0.0.1:5000")
    print("=" * 55)
    print("  Make sure step7_train_all.py has been run first!")
    print("=" * 55)
    app.run(debug=False, host="0.0.0.0", port=5000)
