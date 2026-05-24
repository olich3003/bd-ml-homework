from __future__ import annotations

import pandas as pd

from bd_ml_homework.db import get_engine, read_table
from bd_ml_homework.processing import clip_outliers_iqr
from bd_ml_homework.storage import upload_partitioned_by_date


TABLES = {
    "wells": None,
    "production": "date",
    "well_telemetry": "timestamp",
    "well_targets": "date",
    "pumps": None,
    "pump_sensors": "timestamp",
    "pump_failures": "failure_date",
    "deliveries": "date",
    "drivers": None,
    "vehicles": None,
}

NUMERIC_COLUMNS = {
    "production": ["oil_ton", "gas_m3", "water_m3", "energy_kwh", "downtime_hours", "temperature", "pressure"],
    "well_telemetry": [
        "pump_speed_rpm",
        "pump_current",
        "pressure_in",
        "pressure_out",
        "temperature",
        "vibration",
        "oil_flow_rate",
    ],
    "pump_sensors": ["temperature", "vibration", "current", "rpm", "pressure"],
    "deliveries": ["volume_ton", "cost_usd", "delay_hours", "distance_km"],
}


def clean_table(table_name: str, df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    for column in data.columns:
        if "date" in column or "timestamp" in column:
            data[column] = pd.to_datetime(data[column], errors="coerce")

    numeric_columns = NUMERIC_COLUMNS.get(table_name, [])
    if numeric_columns:
        for column in numeric_columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
        data = clip_outliers_iqr(data, numeric_columns)

    if table_name == "production":
        data["temperature"] = data["temperature"].fillna(data["temperature"].median())
        data["pressure"] = data["pressure"].fillna(data["pressure"].median())
        data["downtime_ratio"] = data["downtime_hours"].fillna(0) / 24

    if table_name == "deliveries":
        data["cost_per_km"] = data["cost_usd"] / data["distance_km"].replace(0, pd.NA)

    return data


def main() -> None:
    engine = get_engine()
    total_files = 0

    for table_name, date_column in TABLES.items():
        df = read_table(table_name, engine)
        cleaned = clean_table(table_name, df)
        keys = upload_partitioned_by_date(cleaned, f"bronze/{table_name}", date_column)
        total_files += len(keys)
        print(f"Exported {table_name}: {len(cleaned)} rows, {len(keys)} parquet files")

    print(f"ETL export finished: {total_files} parquet files uploaded to MinIO")


if __name__ == "__main__":
    main()
