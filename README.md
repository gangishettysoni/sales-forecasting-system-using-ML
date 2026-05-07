# Sales Forecasting System — README

## Project Structure

```
forecasting system/
├── step1_data_loader.py        # Load + clean Excel data, resample to weekly
├── step2_feature_engineering.py # Lag, rolling, calendar, holiday features
├── step3_model_sarima.py       # ARIMA model with month dummies
├── step4_model_prophet.py      # Facebook Prophet model
├── step5_model_xgboost.py      # XGBoost with lag features
├── step6_model_lstm.py         # LSTM deep learning model
├── step7_train_all.py          # Train all models, compare, save outputs
├── app.py                      # Flask REST API
├── run.py                      # ONE FILE TO RUN EVERYTHING
├── requirements.txt
└── outputs/                    # Created automatically after training
    ├── forecasts.csv
    ├── model_comparison.csv
    └── best_model_map.json
```

## How To Run (Step by Step)

### Step 1 — Install packages (only once)
Open Command Prompt in this folder and run:
```
py -m pip install -r requirements.txt
```

### Step 2 — Run the full pipeline
```
py run.py
```

That single command will:
1. Load the Excel file
2. Clean and resample data to weekly
3. Train ARIMA, Prophet, XGBoost, LSTM for all 43 states
4. Compare RMSE and pick the best model per state
5. Generate 8-week forecasts
6. Save results to outputs/
7. Start the REST API at http://127.0.0.1:5000

---

## API Endpoints

| URL | What it returns |
|-----|----------------|
| http://127.0.0.1:5000/ | API info |
| http://127.0.0.1:5000/health | Health check |
| http://127.0.0.1:5000/states | All 43 state names |
| http://127.0.0.1:5000/forecast/Alabama | 8-week forecast for Alabama |
| http://127.0.0.1:5000/forecast/Texas | 8-week forecast for Texas |
| http://127.0.0.1:5000/forecast/Alabama?weeks=4 | 4-week forecast |
| http://127.0.0.1:5000/forecast/all | Forecasts for all states |
| http://127.0.0.1:5000/models | Which model won per state |
| http://127.0.0.1:5000/comparison | Full RMSE table |

---

## Models Used

| Model | What it does |
|-------|-------------|
| ARIMA | Statistical model, handles trend + seasonality via month dummies |
| Prophet | Facebook's model, handles trend + holidays automatically |
| XGBoost | ML model using lag + rolling + calendar features |
| LSTM | Deep learning model using sliding window of past 13 weeks |

## Feature Engineering

- **Lag features**: sales 1, 4, 8, 13 weeks ago
- **Rolling stats**: mean and std over 4, 8, 13 week windows
- **Calendar**: week of year, month, quarter, year
- **Holiday flag**: 1 if any US holiday falls in that week

## Model Selection

After training, each model is evaluated on the last 8 weeks of data (validation set).
The model with the lowest RMSE (Root Mean Squared Error) is selected as the winner
and used to generate the final 8-week future forecast.
