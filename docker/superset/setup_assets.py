from __future__ import annotations

import json
from dataclasses import dataclass

import requests


SUPERSET_URL = "http://localhost:8088"
USERNAME = "admin"
PASSWORD = "admin"
DATABASE_NAME = "BD ML PostgreSQL"
DATABASE_URI = "postgresql+psycopg2://bd_ml_user:bd_ml_password@postgres:5432/bd_ml"
DASHBOARD_TITLE = "BD ML Analytics"
DASHBOARD_SLUG = "bd-ml-analytics"


@dataclass(frozen=True)
class Dataset:
    name: str
    id: int


class SupersetClient:
    def __init__(self) -> None:
        self.session = requests.Session()
        login = self.session.post(
            f"{SUPERSET_URL}/api/v1/security/login",
            json={"username": USERNAME, "password": PASSWORD, "provider": "db", "refresh": True},
            timeout=30,
        )
        login.raise_for_status()
        token = login.json()["access_token"]
        self.headers = {"Authorization": f"Bearer {token}"}
        csrf = self.session.get(
            f"{SUPERSET_URL}/api/v1/security/csrf_token/",
            headers=self.headers,
            timeout=30,
        )
        csrf.raise_for_status()
        self.headers["X-CSRFToken"] = csrf.json()["result"]
        self.headers["Content-Type"] = "application/json"

    def get_list(self, resource: str) -> list[dict]:
        response = self.session.get(
            f"{SUPERSET_URL}/api/v1/{resource}/",
            headers=self.headers,
            params={"page_size": 500},
            timeout=30,
        )
        response.raise_for_status()
        return response.json().get("result", [])

    def post(self, resource: str, payload: dict) -> dict:
        response = self.session.post(
            f"{SUPERSET_URL}/api/v1/{resource}/",
            headers=self.headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def put(self, resource: str, item_id: int, payload: dict) -> dict:
        response = self.session.put(
            f"{SUPERSET_URL}/api/v1/{resource}/{item_id}",
            headers=self.headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()


def metric(column: str, aggregate: str = "SUM", label: str | None = None) -> dict:
    return {
        "aggregate": aggregate,
        "column": {"column_name": column},
        "expressionType": "SIMPLE",
        "label": label or f"{aggregate}({column})",
        "optionName": f"metric_{aggregate.lower()}_{column}",
    }


def adhoc_numeric_filter(column: str, operator: str, value) -> dict:
    return {
        "clause": "WHERE",
        "comparator": value,
        "expressionType": "SIMPLE",
        "filterOptionName": f"filter_{column}_{operator}_{value}",
        "isExtra": False,
        "isNew": False,
        "operator": operator,
        "subject": column,
    }


def chart_payload(name: str, viz_type: str, dataset: Dataset, params: dict) -> dict:
    full_params = {
        "datasource": f"{dataset.id}__table",
        "viz_type": viz_type,
        "slice_id": None,
        "time_range": "No filter",
        "adhoc_filters": [],
        "row_limit": 10000,
        **params,
    }
    return {
        "slice_name": name,
        "viz_type": viz_type,
        "datasource_id": dataset.id,
        "datasource_type": "table",
        "params": json.dumps(full_params),
    }


def build_position_json(chart_ids: list[int]) -> str:
    position = {
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"], "meta": {}},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": [], "meta": {}},
    }

    for row_number, chunk_start in enumerate(range(0, len(chart_ids), 2), start=1):
        row_id = f"ROW-{row_number}"
        position["GRID_ID"]["children"].append(row_id)
        position[row_id] = {"type": "ROW", "id": row_id, "children": [], "meta": {}}
        for chart_id in chart_ids[chunk_start : chunk_start + 2]:
            chart_node_id = f"CHART-{chart_id}"
            position[row_id]["children"].append(chart_node_id)
            position[chart_node_id] = {
                "type": "CHART",
                "id": chart_node_id,
                "children": [],
                "meta": {"chartId": chart_id, "height": 50, "width": 6},
            }

    return json.dumps(position)


def ensure_database(client: SupersetClient) -> int:
    for database in client.get_list("database"):
        if database["database_name"] == DATABASE_NAME:
            return database["id"]

    result = client.post(
        "database",
        {
            "database_name": DATABASE_NAME,
            "sqlalchemy_uri": DATABASE_URI,
            "expose_in_sqllab": True,
            "allow_run_async": False,
        },
    )
    return result["id"]


def ensure_datasets(client: SupersetClient, database_id: int) -> dict[str, Dataset]:
    existing = {item["table_name"]: item["id"] for item in client.get_list("dataset")}
    dataset_names = [
        "mart_production",
        "mart_failures",
        "mart_logistics",
        "ml_debit_predictions",
        "ml_model_metrics",
    ]

    datasets: dict[str, Dataset] = {}
    for name in dataset_names:
        dataset_id = existing.get(name)
        if not dataset_id:
            created = client.post("dataset", {"database": database_id, "schema": "public", "table_name": name})
            dataset_id = created["id"]
        datasets[name] = Dataset(name=name, id=dataset_id)
    return datasets


def ensure_chart(client: SupersetClient, payload: dict) -> int:
    existing = {item["slice_name"]: item["id"] for item in client.get_list("chart")}
    chart_id = existing.get(payload["slice_name"])
    if chart_id:
        client.put("chart", chart_id, payload)
        return chart_id
    created = client.post("chart", payload)
    return created["id"]


def ensure_charts(client: SupersetClient, datasets: dict[str, Dataset]) -> list[int]:
    production = datasets["mart_production"]
    failures = datasets["mart_failures"]
    logistics = datasets["mart_logistics"]
    predictions = datasets["ml_debit_predictions"]
    model_metrics = datasets["ml_model_metrics"]

    payloads = [
        chart_payload(
            "Production over time",
            "echarts_timeseries_line",
            production,
            {"x_axis": "date", "time_grain_sqla": "P1D", "metrics": [metric("daily_oil_ton")]},
        ),
        chart_payload(
            "Top wells by oil production",
            "echarts_timeseries_bar",
            production,
            {"x_axis": "name", "metrics": [metric("daily_oil_ton")], "order_desc": True},
        ),
        chart_payload(
            "Pressure vs debit",
            "echarts_timeseries_scatter",
            production,
            {"x_axis": "avg_pressure", "metrics": [metric("daily_oil_ton", "AVG", "AVG(daily_oil_ton)")], "groupby": ["name"]},
        ),
        chart_payload(
            "Actual vs predicted debit",
            "echarts_timeseries_line",
            predictions,
            {
                "x_axis": "prediction_timestamp",
                "time_grain_sqla": "PT1H",
                "metrics": [
                    metric("daily_oil_ton", "AVG", "Actual debit"),
                    metric("predicted_daily_oil_ton", "AVG", "Predicted debit"),
                ],
                "groupby": ["well_id"],
            },
        ),
        chart_payload(
            "Model quality by algorithm",
            "echarts_timeseries_bar",
            model_metrics,
            {
                "x_axis": "model_name",
                "metrics": [
                    metric("mae", "AVG", "MAE"),
                    metric("rmse", "AVG", "RMSE"),
                ],
                "order_desc": True,
            },
        ),
        chart_payload(
            "Pump anomalies over time",
            "echarts_timeseries_bar",
            failures,
            {
                "x_axis": "timestamp",
                "time_grain_sqla": "PT1H",
                "metrics": [metric("pump_id", "COUNT", "Anomalies")],
                "groupby": ["pump_id"],
                "adhoc_filters": [adhoc_numeric_filter("is_anomaly", "==", True)],
            },
        ),
        chart_payload(
            "Vibration before failures",
            "echarts_timeseries_line",
            failures,
            {"x_axis": "timestamp", "time_grain_sqla": "PT1H", "metrics": [metric("vibration", "AVG", "AVG(vibration)")], "groupby": ["pump_id"]},
        ),
        chart_payload(
            "Delay vs weather",
            "echarts_timeseries_bar",
            logistics,
            {"x_axis": "weather_conditions", "metrics": [metric("delay_hours", "AVG", "AVG(delay_hours)")]},
        ),
        chart_payload(
            "Cost vs distance",
            "echarts_timeseries_scatter",
            logistics,
            {"x_axis": "distance_km", "metrics": [metric("cost_usd", "AVG", "AVG(cost_usd)")], "groupby": ["weather_conditions"]},
        ),
        chart_payload(
            "Driver KPI table",
            "table",
            logistics,
            {
                "groupby": ["name"],
                "metrics": [
                    metric("delivery_id", "COUNT", "Deliveries"),
                    metric("delay_hours", "AVG", "AVG(delay_hours)"),
                    metric("cost_per_km", "AVG", "AVG(cost_per_km)"),
                ],
                "all_columns": [],
                "percent_metrics": [],
                "order_by_cols": [],
            },
        ),
    ]
    return [ensure_chart(client, payload) for payload in payloads]


def ensure_dashboard(client: SupersetClient, chart_ids: list[int]) -> int:
    payload = {
        "dashboard_title": DASHBOARD_TITLE,
        "slug": DASHBOARD_SLUG,
        "published": True,
        "position_json": build_position_json(chart_ids),
        "json_metadata": json.dumps({"label_colors": {}, "timed_refresh_immune_slices": []}),
    }

    for dashboard in client.get_list("dashboard"):
        if dashboard["dashboard_title"] == DASHBOARD_TITLE or dashboard.get("slug") == DASHBOARD_SLUG:
            dashboard_id = dashboard["id"]
            client.put("dashboard", dashboard_id, payload)
            return dashboard_id

    created = client.post("dashboard", payload)
    return created["id"]


def sync_metadata_and_attach_charts(dashboard_id: int, chart_ids: list[int], dataset_names: list[str]) -> None:
    from superset.app import create_app

    app = create_app()
    with app.app_context():
        from superset import db
        from superset.connectors.sqla.models import SqlaTable
        from superset.models.dashboard import Dashboard
        from superset.models.slice import Slice

        for name in dataset_names:
            dataset = db.session.query(SqlaTable).filter_by(table_name=name).one()
            dataset.fetch_metadata()

        dashboard = db.session.query(Dashboard).filter_by(id=dashboard_id).one()
        charts = db.session.query(Slice).filter(Slice.id.in_(chart_ids)).all()
        dashboard.slices = charts
        db.session.commit()


def main() -> None:
    client = SupersetClient()
    database_id = ensure_database(client)
    datasets = ensure_datasets(client, database_id)
    chart_ids = ensure_charts(client, datasets)
    dashboard_id = ensure_dashboard(client, chart_ids)
    sync_metadata_and_attach_charts(dashboard_id, chart_ids, [dataset.name for dataset in datasets.values()])

    print(f"Database id: {database_id}")
    print(f"Datasets: {', '.join(f'{name}={dataset.id}' for name, dataset in datasets.items())}")
    print(f"Charts: {chart_ids}")
    print(f"Dashboard: {SUPERSET_URL}/superset/dashboard/{dashboard_id}/")


if __name__ == "__main__":
    main()
