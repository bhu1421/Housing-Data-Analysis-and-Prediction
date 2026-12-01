"""Train and apply a one-month-ahead ZIP-level price forecast."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import dump
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HISTORY = PROJECT_ROOT / "data/raw/HouseTS.csv"
DEFAULT_FORECAST_MODEL = PROJECT_ROOT / "models/zip_price_forecast.pkl"
HISTORY_COLUMNS = ["date", "zipcode", "price"]
FEATURES = ["log_price", "change_1", "change_2", "change_3", "change_12", "forecast_month"]
VALIDATION_START = pd.Period("2020-01", freq="M")
HOLDOUT_START = pd.Period("2022-01", freq="M")


def read_price_history(source):
    return pd.read_csv(
        source, usecols=lambda name: name in HISTORY_COLUMNS, dtype={"zipcode": "string"}
    )


def build_examples(history: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in HISTORY_COLUMNS if column not in history]
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}.")
    if history.empty:
        raise ValueError("The price history is empty.")

    rows = history[HISTORY_COLUMNS].copy()
    dates = pd.to_datetime(rows["date"].astype("string"), format="mixed", errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError("Enter valid dates in YYYY-MM or YYYY-MM-DD format.")
    rows["month"] = dates.dt.tz_localize(None).dt.to_period("M")
    rows["zipcode"] = rows["zipcode"].astype("string").str.strip()
    if not rows["zipcode"].str.fullmatch(r"[0-9]{1,5}", na=False).all():
        raise ValueError("ZIP codes must contain one to five digits.")
    rows["zipcode"] = rows["zipcode"].str.zfill(5)
    rows["price"] = pd.to_numeric(rows["price"], errors="coerce").astype(float)
    if not (np.isfinite(rows["price"]) & rows["price"].gt(0)).all():
        raise ValueError("Every observed price must be a positive dollar amount.")
    if rows.duplicated(["zipcode", "month"]).any():
        raise ValueError("Supply one price per ZIP code and month. The CSV contains duplicate observations.")

    rows = rows.sort_values(["zipcode", "month"]).reset_index(drop=True)
    rows["log_price"] = np.log(rows["price"])
    by_zip = rows.groupby("zipcode", sort=False)
    for lag in (1, 2, 3, 12):
        consecutive = by_zip["month"].shift(lag).eq(rows["month"] - lag)
        rows[f"change_{lag}"] = (rows["log_price"] - by_zip["log_price"].shift(lag)).where(consecutive)
    rows["target_month"] = rows["month"] + 1
    rows["forecast_month"] = rows["target_month"].dt.month
    rows["target_price"] = by_zip["price"].shift(-1).where(
        by_zip["month"].shift(-1).eq(rows["target_month"])
    )
    return rows


def predict_prices(rows: pd.DataFrame, model) -> np.ndarray:
    if model is None:
        return rows["price"].to_numpy()
    return rows["price"].to_numpy() * np.exp(model.predict(rows[FEATURES]).astype(float))


def train_forecast(history_path=DEFAULT_HISTORY, output_path=DEFAULT_FORECAST_MODEL):
    rows = build_examples(read_price_history(history_path)).dropna(
        subset=["change_3", "target_price"]
    )
    train = rows.loc[rows["target_month"] < VALIDATION_START]
    validation = rows.loc[rows["target_month"].between(VALIDATION_START, HOLDOUT_START, inclusive="left")]
    holdout = rows.loc[rows["target_month"] >= HOLDOUT_START]
    if train.empty or validation.empty or holdout.empty:
        raise ValueError("Training requires price history before 2020, in 2020–2021, and in 2022 or later.")

    model = XGBRegressor(
        n_estimators=180, max_depth=5, learning_rate=0.07, subsample=0.85,
        colsample_bytree=0.9, random_state=42, n_jobs=4, tree_method="hist",
    )
    model.fit(train[FEATURES], np.log(train["target_price"] / train["price"]))
    validation_baseline = mean_absolute_error(validation["target_price"], validation["price"])
    validation_xgboost = mean_absolute_error(validation["target_price"], predict_prices(validation, model))
    if validation_xgboost < validation_baseline:
        development = pd.concat([train, validation], ignore_index=True)
        model.fit(development[FEATURES], np.log(development["target_price"] / development["price"]))
        method = "XGBoost"
        trained_through = str(development["target_month"].max())
    else:
        model = None
        method = "Last observed price"
        trained_through = None

    actual = holdout["target_price"]
    forecast = predict_prices(holdout, model)
    report = {
        "method": method,
        "trained_through": trained_through,
        "validation_xgboost_mae": validation_xgboost,
        "validation_baseline_mae": validation_baseline,
        "holdout_start": str(holdout["target_month"].min()),
        "holdout_end": str(holdout["target_month"].max()),
        "holdout_rows": len(holdout),
        "holdout_mae": mean_absolute_error(actual, forecast),
        "holdout_rmse": mean_squared_error(actual, forecast) ** 0.5,
        "holdout_baseline_mae": mean_absolute_error(actual, holdout["price"]),
        "holdout_baseline_rmse": mean_squared_error(actual, holdout["price"]) ** 0.5,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        dump({"model": model, "report": report}, staged)
        staged.replace(output)
    return report


def forecast_next_month(history: pd.DataFrame, model) -> tuple[pd.DataFrame, int]:
    rows = build_examples(history)
    cutoff = rows["month"].max()
    eligible = rows.loc[rows["month"].eq(cutoff) & rows["change_3"].notna()]
    if eligible.empty:
        raise ValueError(
            f"At least one ZIP needs four consecutive months ending in {cutoff.strftime('%B %Y')}."
        )

    results = eligible[["zipcode", "month", "target_month", "price"]].copy()
    results = results.rename(columns={"price": "last_price"})
    results["forecast_price"] = predict_prices(eligible, model)
    return results.reset_index(drop=True), rows["zipcode"].nunique() - len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_FORECAST_MODEL)
    args = parser.parse_args()
    report = train_forecast(args.history, args.output)
    print(f"Saved {report['method']} forecast to {args.output}")
    print(
        f"Holdout {report['holdout_start']} to {report['holdout_end']} "
        f"({report['holdout_rows']:,} forecasts): MAE ${report['holdout_mae']:,.2f}, "
        f"baseline MAE ${report['holdout_baseline_mae']:,.2f}"
    )
