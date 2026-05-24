from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from bd_ml_homework.config import settings


def get_engine() -> Engine:
    return create_engine(settings.postgres_url)


def read_table(table_name: str, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    return pd.read_sql(text(f"select * from {table_name}"), engine)


def write_table(df: pd.DataFrame, table_name: str, engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    df.to_sql(table_name, engine, if_exists="replace", index=False)
