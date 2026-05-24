from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bd_ml_homework.db import get_engine, read_table, write_table
from bd_ml_homework.storage import upload_partitioned_by_date


FEATURES = [
    "avg_pump_speed_rpm",
    "avg_pump_current",
    "avg_pressure_in",
    "avg_pressure_out",
    "avg_temperature",
    "avg_vibration",
    "avg_oil_flow_rate",
    "work_hours",
]


def prepare_dataset(engine) -> pd.DataFrame:
    telemetry = read_table("well_telemetry", engine)
    targets = read_table("well_targets", engine)

    telemetry["timestamp"] = pd.to_datetime(telemetry["timestamp"])
    telemetry["date"] = telemetry["timestamp"].dt.date
    targets["date"] = pd.to_datetime(targets["date"]).dt.date

    daily = (
        telemetry.groupby(["well_id", "date"], as_index=False)
        .agg(
            avg_pump_speed_rpm=("pump_speed_rpm", "mean"),
            avg_pump_current=("pump_current", "mean"),
            avg_pressure_in=("pressure_in", "mean"),
            avg_pressure_out=("pressure_out", "mean"),
            avg_temperature=("temperature", "mean"),
            avg_vibration=("vibration", "mean"),
            avg_oil_flow_rate=("oil_flow_rate", "mean"),
            work_hours=("timestamp", "count"),
        )
    )

    dataset = daily.merge(targets, on=["well_id", "date"], how="inner")
    dataset["date"] = pd.to_datetime(dataset["date"])
    dataset["prediction_timestamp"] = dataset["date"]
    dataset = dataset.dropna(subset=FEATURES + ["daily_oil_ton"])

    if len(dataset) >= 5:
        return dataset

    hourly = telemetry.merge(targets, on=["well_id", "date"], how="inner")
    hourly_dataset = pd.DataFrame(
        {
            "well_id": hourly["well_id"],
            "date": pd.to_datetime(hourly["date"]),
            "prediction_timestamp": hourly["timestamp"],
            "avg_pump_speed_rpm": hourly["pump_speed_rpm"],
            "avg_pump_current": hourly["pump_current"],
            "avg_pressure_in": hourly["pressure_in"],
            "avg_pressure_out": hourly["pressure_out"],
            "avg_temperature": hourly["temperature"],
            "avg_vibration": hourly["vibration"],
            "avg_oil_flow_rate": hourly["oil_flow_rate"],
            "work_hours": hourly["timestamp"].dt.hour + 1,
            "daily_oil_ton": hourly["daily_oil_ton"],
        }
    )
    return hourly_dataset.dropna(subset=FEATURES + ["daily_oil_ton"])


def train_models(dataset: pd.DataFrame):
    x = dataset[FEATURES]
    y = dataset["daily_oil_ton"]

    if len(dataset) < 5:
        raise ValueError("Not enough rows to train a model")

    test_size = max(0.25, min(0.4, 3 / len(dataset)))
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=42)

    candidates = {
        "linear_regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, min_samples_leaf=1),
    }

    results = []
    best_name = ""
    best_model = None
    best_mae = float("inf")

    for name, model in candidates.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        mae = mean_absolute_error(y_test, pred)
        rmse = mean_squared_error(y_test, pred) ** 0.5
        results.append({"model_name": name, "mae": mae, "rmse": rmse, "rows_train": len(x_train), "rows_test": len(x_test)})
        if mae < best_mae:
            best_name = name
            best_model = model
            best_mae = mae

    return best_name, best_model, pd.DataFrame(results)


def main() -> None:
    engine = get_engine()
    dataset = prepare_dataset(engine)
    best_name, model, metrics = train_models(dataset)

    predictions = dataset.copy()
    predictions["predicted_daily_oil_ton"] = model.predict(dataset[FEATURES])
    predictions["prediction_error"] = predictions["daily_oil_ton"] - predictions["predicted_daily_oil_ton"]
    predictions["abs_prediction_error"] = predictions["prediction_error"].abs()
    predictions["model_name"] = best_name

    write_table(dataset, "ml_debit_dataset", engine)
    write_table(predictions, "ml_debit_predictions", engine)
    write_table(metrics, "ml_model_metrics", engine)

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "debit_model.joblib"
    joblib.dump({"model_name": best_name, "features": FEATURES, "model": model}, model_path)

    upload_partitioned_by_date(predictions, "ml/debit_predictions", "date")
    upload_partitioned_by_date(metrics, "ml/model_metrics")

    print(f"Trained best model: {best_name}")
    print(metrics.to_string(index=False))
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
