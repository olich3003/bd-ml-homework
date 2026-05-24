from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from bd_ml_homework.db import get_engine


OUTPUT_DIR = Path("screenshots/superset")


def read_table(name: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    return pd.read_sql_table(name, get_engine(), parse_dates=parse_dates)


def save(fig: plt.Figure, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def production_and_ml() -> None:
    production = read_table("mart_production", parse_dates=["date"])
    predictions = read_table("ml_debit_predictions", parse_dates=["prediction_timestamp"])
    metrics = read_table("ml_model_metrics")

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    daily = production.groupby("date", as_index=False)["daily_oil_ton"].sum()
    sns.lineplot(data=daily, x="date", y="daily_oil_ton", marker="o", ax=axes[0, 0])
    axes[0, 0].set_title("Production over time")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Oil, tons")

    top_wells = production.groupby("name", as_index=False)["daily_oil_ton"].sum()
    top_wells = top_wells.sort_values("daily_oil_ton", ascending=False)
    sns.barplot(data=top_wells, x="name", y="daily_oil_ton", ax=axes[0, 1])
    axes[0, 1].set_title("Top wells by oil production")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Oil, tons")

    sns.scatterplot(data=production, x="avg_pressure", y="daily_oil_ton", hue="name", ax=axes[1, 0])
    axes[1, 0].set_title("Pressure vs debit")
    axes[1, 0].set_xlabel("Average pressure")
    axes[1, 0].set_ylabel("Daily oil, tons")
    axes[1, 0].legend(title="Well", fontsize=8)

    pred_hourly = (
        predictions.groupby(["prediction_timestamp", "well_id"], as_index=False)
        .agg(actual=("daily_oil_ton", "mean"), predicted=("predicted_daily_oil_ton", "mean"))
    )
    for well_id, group in pred_hourly.groupby("well_id"):
        axes[1, 1].plot(group["prediction_timestamp"], group["actual"], label=f"Actual {well_id}")
        axes[1, 1].plot(group["prediction_timestamp"], group["predicted"], linestyle="--", label=f"Predicted {well_id}")
    axes[1, 1].set_title("Actual vs predicted debit")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("Daily oil, tons")
    axes[1, 1].legend(fontsize=8)

    save(fig, "dashboard-01-production-ml.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    metrics_long = metrics.melt(id_vars="model_name", value_vars=["mae", "rmse"], var_name="metric", value_name="value")
    sns.barplot(data=metrics_long, x="model_name", y="value", hue="metric", ax=ax)
    ax.set_title("Model quality by algorithm")
    ax.set_xlabel("")
    ax.set_ylabel("Metric value")
    save(fig, "dashboard-02-model-quality.png")


def failures_and_logistics() -> None:
    failures = read_table("mart_failures", parse_dates=["timestamp"])
    logistics = read_table("mart_logistics", parse_dates=["date"])

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    anomalies = failures[failures["is_anomaly"]].copy()
    anomalies["hour"] = anomalies["timestamp"].dt.floor("h")
    anomaly_counts = anomalies.groupby(["hour", "pump_id"], as_index=False).size()
    sns.barplot(data=anomaly_counts, x="hour", y="size", hue="pump_id", ax=axes[0, 0])
    axes[0, 0].set_title("Pump anomalies over time")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Anomalies")
    axes[0, 0].tick_params(axis="x", rotation=30)

    sns.lineplot(data=failures, x="timestamp", y="vibration", hue="pump_id", marker="o", ax=axes[0, 1])
    axes[0, 1].set_title("Vibration before failures")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Vibration")

    delay = logistics.groupby("weather_conditions", as_index=False)["delay_hours"].mean()
    weather_order = ["Clear", "Cloudy", "Fog", "Rain", "Snow"]
    sns.barplot(data=delay, x="weather_conditions", y="delay_hours", order=weather_order, ax=axes[1, 0])
    axes[1, 0].set_title("Delay vs weather")
    axes[1, 0].set_xlabel("")
    axes[1, 0].set_ylabel("Average delay, hours")

    sns.scatterplot(data=logistics, x="distance_km", y="cost_usd", hue="weather_conditions", ax=axes[1, 1])
    axes[1, 1].set_title("Cost vs distance")
    axes[1, 1].set_xlabel("Distance, km")
    axes[1, 1].set_ylabel("Cost, USD")
    axes[1, 1].legend(title="Weather", fontsize=8)

    save(fig, "dashboard-03-failures-logistics.png")

    driver_kpi = (
        logistics.groupby("name", as_index=False)
        .agg(
            deliveries=("delivery_id", "count"),
            avg_delay_hours=("delay_hours", "mean"),
            avg_cost_per_km=("cost_per_km", "mean"),
        )
        .sort_values(["deliveries", "avg_delay_hours"], ascending=[False, True])
    )
    rounded = driver_kpi.copy()
    rounded["avg_delay_hours"] = rounded["avg_delay_hours"].round(2)
    rounded["avg_cost_per_km"] = rounded["avg_cost_per_km"].round(2)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    ax.set_title("Driver KPI table", loc="left", pad=16)
    table = ax.table(cellText=rounded.values, colLabels=rounded.columns, loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    save(fig, "dashboard-04-driver-kpi.png")


def main() -> None:
    sns.set_theme(style="whitegrid")
    production_and_ml()
    failures_and_logistics()
    print(f"Saved dashboard screenshots to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
