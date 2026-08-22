# Sales Forecast Studio — User Guide

This project forecasts daily retail demand from Kaggle's **Store Sales – Time Series Forecasting** dataset. The Streamlit dashboard lets you explore historical sales, compare models on a chronological holdout, and project future demand for a selected portfolio.

## 1. Prerequisites

Install Python 3.10 or later. Open PowerShell in the project folder, then install the required packages:

```powershell
pip install -r requirements.txt
```

## 2. Download the Kaggle data

1. Create a Kaggle account and accept the rules for the [Store Sales competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data).
2. Download the competition ZIP file.
3. Extract its contents into `data/raw/`.

After extraction, this folder must include:

```text
data/raw/
  train.csv
  test.csv
  stores.csv
  holidays_events.csv
  transactions.csv
  oil.csv
```

### Authenticate the Kaggle CLI (first time only)

Use Kaggle's browser login:

```powershell
kaggle auth login
```

Complete the browser authorization, return to PowerShell, and confirm the CLI can access your account:

```powershell
kaggle competitions list --search store-sales
```

Alternatively, create an API token in [Kaggle settings](https://www.kaggle.com/settings/api) and set it for the current PowerShell session:

```powershell
$env:KAGGLE_API_TOKEN = "paste-your-token-here"
```

Do not commit a token or save it in project files.

### Download and extract with the CLI

Only run the extraction command after the download succeeds:

```powershell
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
Expand-Archive data/raw/store-sales-time-series-forecasting.zip -DestinationPath data/raw
```

## 3. Train a forecasting model

Choose the stores and product families you want to model. This example trains the same portfolio selected by default in the dashboard:

```powershell
python train.py --stores 1,2,3 --families "AUTOMOTIVE,BABY CARE,BEVERAGES" --epochs 30
```

Training can take several minutes on a CPU. When it completes, the terminal prints the holdout MAE for each model. Saved models, metrics, and validation predictions appear in `models/selected_portfolio/`.

For a quick connection test, use `--epochs 2`. Do not use this quick model as your final portfolio result.

## 4. Run the dashboard

Start Streamlit:

```powershell
streamlit run app.py
```

Open the local URL Streamlit displays, usually `http://localhost:8501`.

In the sidebar:

1. Select stores **1, 2, and 3**.
2. Select **AUTOMOTIVE**, **BABY CARE**, and **BEVERAGES**.
3. Choose the forecast horizon.
4. Enable **Use trained LSTM–XGBoost ensemble**.

The trained-model option appears only when the selected filters exactly match the portfolio used in `train.py`. For other filters, the dashboard uses the seasonal-naive baseline until you train a model for that exact portfolio.

## 5. Read the results

- **Sales trend:** historical daily units sold for the selected portfolio.
- **Forward demand forecast:** projected future units. Blue is actual history; orange is the forecast; the shaded band is a planning range.
- **Forecast quality:** the mean absolute error (MAE) on the final 28 days, which were not used while fitting the models. Lower MAE is better.
- **Where demand is concentrated:** product families contributing the most units sold.

The advanced forecast uses an LSTM for the base time-series pattern, XGBoost to correct LSTM residual errors with calendar and promotion features, and a Ridge meta-learner to combine them. The system deploys the stack only if it outperforms the simpler residual model on untouched holdout data.

## Important limitations

- Future promotion values are unknown in the supplied training data, so future projections assume zero promotions.
- The forecasting output supports inventory and demand-planning discussions; it is not a guarantee of future sales.
- Use chronological validation only. Random train/test splits would leak future information and give misleading accuracy.
