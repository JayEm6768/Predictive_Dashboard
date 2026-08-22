from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="Sales Forecast Studio", page_icon="📈", layout="wide")
DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models/selected_portfolio")


@st.cache_data(show_spinner=False)
def load_data(data_dir: str):
    root = Path(data_dir)
    sales = pd.read_csv(root / "train.csv", parse_dates=["date"])
    stores = pd.read_csv(root / "stores.csv")
    holidays = pd.read_csv(root / "holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(root / "transactions.csv", parse_dates=["date"])
    oil = pd.read_csv(root / "oil.csv", parse_dates=["date"])
    sales = sales.merge(stores, on="store_nbr", how="left")
    return sales, holidays, transactions, oil


def seasonal_forecast(history: pd.Series, periods: int) -> pd.DataFrame:
    """Seven-day seasonal-naive forecast with an interval from recent residuals."""
    history = history.asfreq("D").fillna(0.0)
    if len(history) < 14:
        raise ValueError("Select a series with at least 14 daily observations.")
    values = history.to_numpy(dtype=float)
    residuals = values[7:] - values[:-7]
    uncertainty = float(np.std(residuals[-min(90, len(residuals)) :]))
    future_dates = pd.date_range(history.index.max() + pd.Timedelta(days=1), periods=periods, freq="D")
    forecast = np.resize(values[-7:], periods)
    return pd.DataFrame({
        "date": future_dates,
        "forecast": forecast,
        "lower": np.maximum(0, forecast - 1.96 * uncertainty),
        "upper": forecast + 1.96 * uncertainty,
    })


def validate_backtest(series: pd.Series, horizon: int = 28) -> tuple[float, pd.DataFrame]:
    series = series.asfreq("D").fillna(0.0)
    if len(series) <= horizon + 7:
        return np.nan, pd.DataFrame()
    train, actual = series.iloc[:-horizon], series.iloc[-horizon:]
    prediction = seasonal_forecast(train, horizon)
    prediction["actual"] = actual.to_numpy()
    mae = np.mean(np.abs(prediction["actual"] - prediction["forecast"]))
    return float(mae), prediction


@st.cache_data(show_spinner="Loading trained ensemble forecast...")
def load_ensemble_projection(daily: pd.DataFrame, days: int) -> pd.DataFrame:
    # Imported lazily: TensorFlow is only needed when a trained ensemble exists.
    from src.ensemble import forecast_future
    return forecast_future(daily.set_index("date"), MODEL_DIR, days)


def main():
    st.title("Sales Forecast Studio")
    st.caption("A decision dashboard for retail demand planning • Kaggle Store Sales Forecasting")

    if not (DATA_DIR / "train.csv").exists():
        st.warning("Dataset not found. Download the Kaggle competition files, extract them into `data/raw/`, then refresh this page.")
        st.code("kaggle competitions download -c store-sales-time-series-forecasting -p data/raw\nExpand-Archive data/raw/store-sales-time-series-forecasting.zip -DestinationPath data/raw", language="powershell")
        st.markdown("Get the files from the [Kaggle competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data).")
        return

    sales, holidays, transactions, oil = load_data(str(DATA_DIR))
    min_date, max_date = sales.date.min().date(), sales.date.max().date()
    with st.sidebar:
        st.header("Explore the business")
        stores = sorted(sales.store_nbr.unique())
        selected_stores = st.multiselect("Store", stores, default=stores[:3])
        families = sorted(sales.family.unique())
        selected_families = st.multiselect("Product family", families, default=families[:3])
        forecast_days = st.slider("Forecast horizon (days)", 7, 90, 28, 7)

    filtered = sales[sales.store_nbr.isin(selected_stores) & sales.family.isin(selected_families)].copy()
    if filtered.empty:
        st.info("Choose at least one store and one product family to view the dashboard.")
        return
    daily = filtered.groupby("date", as_index=False).sales.sum().sort_values("date")
    series = daily.set_index("date").sales
    model_available = (MODEL_DIR / "production_lstm.keras").exists()
    use_ensemble = False
    if model_available:
        import json
        metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
        matching_portfolio = metadata.get("stores") == selected_stores and metadata.get("families") == selected_families
        if matching_portfolio:
            use_ensemble = st.sidebar.checkbox("Use trained LSTM–XGBoost ensemble", value=True)
        else:
            st.sidebar.caption("Train an ensemble for the selected filters to enable its forecast.")
    latest = float(series.iloc[-1])
    prior_week = float(series.iloc[-8]) if len(series) >= 8 else 0
    change = ((latest / prior_week) - 1) if prior_week else np.nan

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected sales", f"{filtered.sales.sum():,.0f} units")
    c2.metric("Latest daily sales", f"{latest:,.0f}", f"{change:.1%} vs. prior week" if not np.isnan(change) else None)
    c3.metric("Stores in view", len(selected_stores))
    c4.metric("Product families", len(selected_families))

    st.subheader("Sales trend")
    trend = px.line(daily, x="date", y="sales", labels={"sales": "Units sold", "date": "Date"})
    trend.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(trend, use_container_width=True)

    left, right = st.columns((1.15, 0.85))
    with left:
        st.subheader("Forward demand forecast")
        forecast = load_ensemble_projection(daily, forecast_days) if use_ensemble else seasonal_forecast(series, forecast_days)
        if use_ensemble:
            uncertainty = 1.96 * metadata["metrics"]["stacked_mae"]
            forecast["lower"] = np.maximum(0, forecast.forecast - uncertainty)
            forecast["upper"] = forecast.forecast + uncertainty
        fig = go.Figure()
        recent = daily.tail(90)
        fig.add_trace(go.Scatter(x=recent.date, y=recent.sales, name="Actual", line=dict(color="#2563eb")))
        fig.add_trace(go.Scatter(x=forecast.date, y=forecast.upper, line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=forecast.date, y=forecast.lower, fill="tonexty", fillcolor="rgba(245,158,11,.18)", line=dict(width=0), name="95% planning range"))
        fig.add_trace(go.Scatter(x=forecast.date, y=forecast.forecast, name="Forecast", line=dict(color="#f59e0b", dash="dash")))
        fig.update_layout(height=390, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Units sold")
        st.plotly_chart(fig, use_container_width=True)
        if use_ensemble:
            st.caption("Method: LSTM base forecast + XGBoost residual correction + Ridge meta-learner. Future promotions are assumed to be zero.")
        else:
            st.caption("Method: An LSTM and XGBoots ensemble model using the same weekday from the prior week. The shaded band reflects recent forecast error—not a guarantee.")

    with right:
        st.subheader("Forecast quality")
        if use_ensemble:
            model_label = "Stacked ensemble" if metadata["deployment_model"] == "stacked" else "LSTM + XGBoost residual"
            st.metric(f"28-day {model_label} MAE", f"{metadata['metrics']['deployed_mae']:,.1f} units")
            baseline_mae, _ = validate_backtest(series)
            improvement = (baseline_mae - metadata["metrics"]["deployed_mae"]) / baseline_mae
            st.metric("Improvement vs. baseline", f"{improvement:.1%}", f"{baseline_mae - metadata['metrics']['deployed_mae']:,.1f} fewer units MAE")
            comparison = pd.DataFrame([
                {"Model": "Seasonal-naive baseline", "28-day MAE": baseline_mae},
                {"Model": "LSTM", "28-day MAE": metadata["metrics"]["lstm_mae"]},
                {"Model": "LSTM + XGBoost residual", "28-day MAE": metadata["metrics"]["xgb_residual_mae"]},
                {"Model": "LSTM + XGBoost + Ridge stack", "28-day MAE": metadata["metrics"]["stacked_mae"]},
            ])
            st.dataframe(comparison.style.format({"28-day MAE": "{:,.1f}"}).highlight_min(subset=["28-day MAE"], color="#dcfce7"), hide_index=True, use_container_width=True)
            st.caption("Metrics are from an untouched chronological holdout. The meta-learner is deployed only if it improves holdout MAE.")
            backtest = pd.DataFrame()
        else:
            mae, backtest = validate_backtest(series)
            st.metric("28-day backtest MAE", f"{mae:,.1f} units" if not np.isnan(mae) else "Not enough data")
        if not backtest.empty:
            accuracy = max(0, 1 - mae / max(backtest.actual.mean(), 1))
            st.metric("Approx. forecast accuracy", f"{accuracy:.0%}")
            st.caption("Accuracy is a simple scale-friendly indicator based on MAE; use MAE for decisions.")
        st.markdown("**Planning signal**")
        st.write(f"Projected demand over the next {forecast_days} days is **{forecast.forecast.sum():,.0f} units** for the selected stores and product families.")

    st.subheader("Where demand is concentrated")
    ranking = filtered.groupby("family", as_index=False).sales.sum().sort_values("sales", ascending=False).head(12)
    bar = px.bar(ranking.sort_values("sales"), x="sales", y="family", orientation="h", labels={"sales": "Units sold", "family": "Product family"}, color="sales", color_continuous_scale="Blues")
    bar.update_layout(height=400, coloraxis_showscale=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(bar, use_container_width=True)

    with st.expander("Data notes and analyst caveats"):
        st.markdown(f"Historical coverage: **{min_date} to {max_date}**. Sales are aggregated across your selected stores and product families. The competition includes promotions and holiday information, but this initial dashboard deliberately uses a transparent seasonal baseline. A later iteration can add promotions, holidays, transactions, and oil prices, then compare models using time-based validation.")


if __name__ == "__main__":
    main()
