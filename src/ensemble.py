from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from xgboost import XGBRegressor


LOOKBACK = 28


def clean_daily_sales(raw: pd.DataFrame, stores: list[int], families: list[str]) -> pd.DataFrame:
    """Create one complete, daily series from Kaggle sales rows.

    Sales are summed at the selected portfolio level; missing calendar days become
    zero. Negative aggregate sales are clipped only for the log-target model.
    """
    needed = {"date", "store_nbr", "family", "sales", "onpromotion"}
    missing = needed.difference(raw.columns)
    if missing:
        raise ValueError(f"train.csv is missing columns: {sorted(missing)}")
    data = raw.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["sales"] = pd.to_numeric(data["sales"], errors="coerce")
    data["onpromotion"] = pd.to_numeric(data["onpromotion"], errors="coerce").fillna(0)
    data = data.dropna(subset=["date", "sales"])
    data = data[data.store_nbr.isin(stores) & data.family.isin(families)]
    if data.empty:
        raise ValueError("No rows match the selected stores and product families.")
    daily = data.groupby("date", as_index=True).agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
    daily = daily.asfreq("D").fillna({"sales": 0, "onpromotion": 0})
    daily["sales"] = daily.sales.clip(lower=0)
    return daily


def calendar_features(index: pd.DatetimeIndex, onpromotion: np.ndarray | None = None) -> pd.DataFrame:
    dates = pd.DatetimeIndex(index)
    frame = pd.DataFrame(index=dates)
    frame["dow_sin"] = np.sin(2 * np.pi * dates.dayofweek / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * dates.dayofweek / 7)
    frame["month_sin"] = np.sin(2 * np.pi * dates.month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * dates.month / 12)
    frame["trend"] = np.arange(len(dates), dtype=float)
    frame["onpromotion"] = 0 if onpromotion is None else onpromotion
    return frame


def build_lstm() -> keras.Model:
    model = keras.Sequential([
        keras.layers.Input(shape=(LOOKBACK, 1)),
        keras.layers.LSTM(48, dropout=0.15),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mae")
    return model


def make_sequences(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([values[i - LOOKBACK:i] for i in range(LOOKBACK, len(values))])
    y = values[LOOKBACK:]
    return x[..., np.newaxis], y


def fit_lstm(history: np.ndarray, epochs: int) -> tuple[keras.Model, StandardScaler]:
    transformed = np.log1p(history).reshape(-1, 1)
    scaler = StandardScaler().fit(transformed)
    scaled = scaler.transform(transformed).ravel()
    x, y = make_sequences(scaled)
    model = build_lstm()
    model.fit(x, y, epochs=epochs, batch_size=32, verbose=0, validation_split=0.1,
              callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    return model, scaler


def recursive_lstm_forecast(model: keras.Model, scaler: StandardScaler, history: np.ndarray, steps: int) -> np.ndarray:
    window = scaler.transform(np.log1p(history).reshape(-1, 1)).ravel()[-LOOKBACK:].tolist()
    predictions = []
    for _ in range(steps):
        value = float(model.predict(np.array(window[-LOOKBACK:])[None, :, None], verbose=0)[0, 0])
        window.append(value)
        predictions.append(value)
    restored = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).ravel()
    return np.maximum(0, np.expm1(restored))


@dataclass
class EnsembleResult:
    metrics: dict[str, float]
    forecast: pd.DataFrame


def train_ensemble(daily: pd.DataFrame, model_dir: Path, epochs: int = 30, test_days: int = 28) -> EnsembleResult:
    """Fit an LSTM + residual XGBoost + Ridge stack using chronological splits.

    The last `test_days` are never used in fitting. The residual model learns
    errors left by LSTM, and the Ridge meta-learner combines LSTM and corrected
    predictions. All evaluation is time ordered to prevent future leakage.
    """
    if len(daily) < LOOKBACK + test_days + 180:
        raise ValueError("At least 236 daily observations are needed for the ensemble.")
    model_dir.mkdir(parents=True, exist_ok=True)
    series = daily.sales.to_numpy(dtype=float)
    cut = len(series) - test_days
    # 70/30 chronological development split: the later section supplies honest
    # base-model predictions to train residual and stacking layers.
    base_cut = max(LOOKBACK + 60, int(cut * 0.70))
    base_history, calibration, test = series[:base_cut], series[base_cut:cut], series[cut:]
    base_model, base_scaler = fit_lstm(base_history, epochs)
    lstm_calibration = recursive_lstm_forecast(base_model, base_scaler, base_history, len(calibration))
    calibration_dates = daily.index[base_cut:cut]
    x_cal = calendar_features(calibration_dates, daily.onpromotion.iloc[base_cut:cut].to_numpy())
    x_cal["lstm_prediction"] = lstm_calibration
    residual_model = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                                  colsample_bytree=0.9, objective="reg:absoluteerror", random_state=42)
    residual_model.fit(x_cal, calibration - lstm_calibration)
    xgb_calibration = lstm_calibration + residual_model.predict(x_cal)
    meta = Ridge(alpha=1.0, positive=True).fit(np.column_stack([lstm_calibration, xgb_calibration]), calibration)

    # Refit base LSTM with every observation preceding the untouched test window.
    final_model, final_scaler = fit_lstm(series[:cut], epochs)
    lstm_test = recursive_lstm_forecast(final_model, final_scaler, series[:cut], test_days)
    x_test = calendar_features(daily.index[cut:], daily.onpromotion.iloc[cut:].to_numpy())
    x_test["lstm_prediction"] = lstm_test
    xgb_test = lstm_test + residual_model.predict(x_test)
    stacked_test = np.maximum(0, meta.predict(np.column_stack([lstm_test, xgb_test])))
    metrics = {
        "lstm_mae": float(mean_absolute_error(test, lstm_test)),
        "xgb_residual_mae": float(mean_absolute_error(test, xgb_test)),
        "stacked_mae": float(mean_absolute_error(test, stacked_test)),
        "stacked_rmse": float(mean_squared_error(test, stacked_test) ** 0.5),
    }
    deployment_model = "stacked" if metrics["stacked_mae"] <= metrics["xgb_residual_mae"] else "xgb_residual"
    metrics["deployed_mae"] = metrics[f"{deployment_model}_mae"]
    final_model.save(model_dir / "lstm.keras")
    joblib.dump(final_scaler, model_dir / "lstm_scaler.joblib")
    joblib.dump(residual_model, model_dir / "residual_xgboost.joblib")
    joblib.dump(meta, model_dir / "meta_ridge.joblib")
    metadata = {"lookback": LOOKBACK, "last_training_date": str(daily.index[cut - 1].date()), "metrics": metrics,
                "deployment_model": deployment_model,
                "feature_columns": list(x_cal.columns)}
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # A separate production LSTM uses every available historical day. It is used
    # only for future dashboard projections; the metrics above remain based on
    # the untouched holdout window.
    production_model, production_scaler = fit_lstm(series, epochs)
    production_model.save(model_dir / "production_lstm.keras")
    joblib.dump(production_scaler, model_dir / "production_lstm_scaler.joblib")
    return EnsembleResult(metrics, pd.DataFrame({"date": daily.index[cut:], "actual": test, "lstm": lstm_test, "xgb_residual": xgb_test, "ensemble": stacked_test}))


def forecast_future(daily: pd.DataFrame, model_dir: Path, days: int) -> pd.DataFrame:
    """Project future demand using the saved production ensemble.

    Promotions are assumed to be zero because this Kaggle training dataset does
    not provide a future promotion plan. Supply known future promotions here in
    a production setting.
    """
    model = keras.models.load_model(model_dir / "production_lstm.keras")
    scaler = joblib.load(model_dir / "production_lstm_scaler.joblib")
    residual_model = joblib.load(model_dir / "residual_xgboost.joblib")
    meta = joblib.load(model_dir / "meta_ridge.joblib")
    history = daily.sales.to_numpy(dtype=float)
    lstm = recursive_lstm_forecast(model, scaler, history, days)
    dates = pd.date_range(daily.index.max() + pd.Timedelta(days=1), periods=days, freq="D")
    features = calendar_features(dates)
    features["lstm_prediction"] = lstm
    corrected = lstm + residual_model.predict(features)
    stacked = np.maximum(0, meta.predict(np.column_stack([lstm, corrected])))
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    forecast = stacked if metadata.get("deployment_model") == "stacked" else np.maximum(0, corrected)
    return pd.DataFrame({"date": dates, "forecast": forecast, "lstm": lstm, "xgb_residual": corrected, "stacked": stacked})
