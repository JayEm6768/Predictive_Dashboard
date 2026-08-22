# Sales Forecast Studio

An analyst-focused Streamlit dashboard using Kaggle's **Store Sales – Time Series Forecasting** competition data. It shows sales trends, product-family concentration, a transparent demand forecast, and a 28-day backtest metric.

## Run locally

1. Install Python 3.10+ and run `pip install -r requirements.txt`.
2. Accept the competition rules on [Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting), then download and extract its files into `data/raw/`.
3. Start the app with `streamlit run app.py`.

The app needs `train.csv`, `stores.csv`, `holidays_events.csv`, `transactions.csv`, and `oil.csv` in `data/raw/`.

## Forecast approach

The initial forecast is a seasonal-naive baseline: each future weekday inherits the prior week's level. It is evaluated with a chronological 28-day holdout using mean absolute error (MAE). The planning interval communicates uncertainty and does not claim certainty.

## Advanced ensemble methodology

Train the portfolio model after downloading the data:

```powershell
python train.py --stores 1,2,3 --families AUTOMOTIVE,BEVERAGES
```

The pipeline cleans and aggregates daily sales, fills missing dates, and uses a log transform for non-negative demand. It then:

1. trains a 28-day-lookback LSTM for the base demand signal;
2. forecasts a later calibration period chronologically;
3. trains XGBoost on the LSTM residuals using calendar, promotion, and LSTM-prediction features; and
4. trains a non-negative Ridge meta-learner to combine the LSTM and residual-corrected forecasts.

The final 28 days are held out from every model-fitting step. The deployment gate uses the stack only when it beats the residual-corrected model on holdout MAE; otherwise the simpler model is deployed. Output models, metrics, metadata, and holdout predictions are written to `models/selected_portfolio/`.
