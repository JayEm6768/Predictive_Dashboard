from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.ensemble import clean_daily_sales, train_ensemble


def parse_args():
    parser = argparse.ArgumentParser(description="Train the LSTM + XGBoost residual ensemble.")
    parser.add_argument("--stores", required=True, help="Comma-separated Kaggle store numbers, e.g. 1,2,3")
    parser.add_argument("--families", required=True, help="Comma-separated product families, e.g. AUTOMOTIVE,BEVERAGES")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--model-dir", default="models/selected_portfolio")
    return parser.parse_args()


def main():
    args = parse_args()
    stores = [int(value.strip()) for value in args.stores.split(",")]
    families = [value.strip() for value in args.families.split(",")]
    raw = pd.read_csv("data/raw/train.csv", parse_dates=["date"])
    daily = clean_daily_sales(raw, stores, families)
    result = train_ensemble(daily, Path(args.model_dir), args.epochs)
    metadata_path = Path(args.model_dir) / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["stores"] = stores
    metadata["families"] = families
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Training complete")
    for name, value in result.metrics.items():
        print(f"{name}: {value:,.3f}")
    result.forecast.to_csv(Path(args.model_dir) / "holdout_predictions.csv", index=False)


if __name__ == "__main__":
    main()
