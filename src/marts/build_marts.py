from __future__ import annotations

import pandas as pd

from bd_ml_homework.db import get_engine, read_table, write_table
from bd_ml_homework.processing import z_score
from bd_ml_homework.storage import upload_partitioned_by_date


def build_mart_production(engine) -> pd.DataFrame:
    production = read_table("production", engine)
    wells = read_table("wells", engine)

    production["date"] = pd.to_datetime(production["date"])
    production["downtime_ratio"] = production["downtime_hours"].fillna(0) / 24
    production["pressure"] = production["pressure"].fillna(production["pressure"].median())
    production["temperature"] = production["temperature"].fillna(production["temperature"].median())

    grouped = (
        production.groupby(["well_id", "date"], as_index=False)
        .agg(
            daily_oil_ton=("oil_ton", "sum"),
            daily_gas_m3=("gas_m3", "sum"),
            daily_water_m3=("water_m3", "sum"),
            energy_kwh=("energy_kwh", "sum"),
            downtime_hours=("downtime_hours", "sum"),
            avg_temperature=("temperature", "mean"),
            avg_pressure=("pressure", "mean"),
            downtime_ratio=("downtime_ratio", "mean"),
        )
        .merge(wells, on="well_id", how="left")
    )
    grouped["oil_per_kwh"] = grouped["daily_oil_ton"] / grouped["energy_kwh"].replace(0, pd.NA)
    grouped["well_rank_by_daily_oil"] = grouped.groupby("date")["daily_oil_ton"].rank(ascending=False, method="dense")
    return grouped


def build_mart_failures(engine) -> pd.DataFrame:
    sensors = read_table("pump_sensors", engine)
    pumps = read_table("pumps", engine)
    failures = read_table("pump_failures", engine)

    sensors["timestamp"] = pd.to_datetime(sensors["timestamp"])
    failures["failure_date"] = pd.to_datetime(failures["failure_date"])

    data = sensors.merge(pumps, on="pump_id", how="left")
    for column in ["temperature", "vibration", "current", "rpm", "pressure"]:
        data[f"{column}_z"] = z_score(data[column]).abs()

    z_columns = ["temperature_z", "vibration_z", "current_z", "rpm_z", "pressure_z"]
    data["anomaly_score"] = data[z_columns].max(axis=1)
    data["is_anomaly"] = data["anomaly_score"] >= 2.0

    next_failures = []
    for _, row in data.iterrows():
        pump_failures = failures[
            (failures["pump_id"] == row["pump_id"])
            & (failures["failure_date"] >= row["timestamp"])
            & (failures["failure_date"] <= row["timestamp"] + pd.Timedelta(days=2))
        ]
        next_failures.append(int(not pump_failures.empty))
    data["failure_within_48h"] = next_failures
    data["risk_score"] = (
        0.35 * data["vibration_z"]
        + 0.25 * data["temperature_z"]
        + 0.20 * data["current_z"]
        + 0.10 * data["rpm_z"]
        + 0.10 * data["pressure_z"]
    ).clip(0, 10)

    return data


def build_mart_logistics(engine) -> pd.DataFrame:
    deliveries = read_table("deliveries", engine)
    drivers = read_table("drivers", engine)
    vehicles = read_table("vehicles", engine)

    deliveries["date"] = pd.to_datetime(deliveries["date"])
    data = deliveries.merge(drivers, on="driver_id", how="left", suffixes=("", "_driver"))
    data = data.merge(vehicles, on="vehicle_id", how="left")
    data["cost_per_km"] = data["cost_usd"] / data["distance_km"].replace(0, pd.NA)
    data["delay_flag"] = data["delay_hours"] > 0
    data["capacity_utilization"] = data["volume_ton"] / data["capacity_ton"].replace(0, pd.NA)
    data["delay_severity"] = pd.cut(
        data["delay_hours"],
        bins=[-0.01, 0, 1, 3, float("inf")],
        labels=["none", "low", "medium", "high"],
    )
    return data


def main() -> None:
    engine = get_engine()
    marts = {
        "mart_production": (build_mart_production(engine), "date"),
        "mart_failures": (build_mart_failures(engine), "timestamp"),
        "mart_logistics": (build_mart_logistics(engine), "date"),
    }

    for table_name, (df, date_column) in marts.items():
        write_table(df, table_name, engine)
        keys = upload_partitioned_by_date(df, f"marts/{table_name}", date_column)
        print(f"Built {table_name}: {len(df)} rows, {len(keys)} parquet files")


if __name__ == "__main__":
    main()
