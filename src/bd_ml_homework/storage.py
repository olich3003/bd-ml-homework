from __future__ import annotations

from io import BytesIO

import boto3
import pandas as pd
from botocore.client import Config

from bd_ml_homework.config import settings


def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=settings.minio_endpoint,
        aws_access_key_id=settings.minio_root_user,
        aws_secret_access_key=settings.minio_root_password,
        config=Config(signature_version="s3v4"),
    )


def ensure_bucket() -> None:
    client = get_s3_client()
    buckets = client.list_buckets().get("Buckets", [])
    if settings.minio_bucket not in {bucket["Name"] for bucket in buckets}:
        client.create_bucket(Bucket=settings.minio_bucket)


def upload_dataframe(df: pd.DataFrame, key: str) -> None:
    buffer = BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)
    get_s3_client().put_object(Bucket=settings.minio_bucket, Key=key, Body=buffer.getvalue())


def upload_partitioned_by_date(
    df: pd.DataFrame,
    prefix: str,
    date_column: str | None = None,
) -> list[str]:
    ensure_bucket()
    uploaded_keys: list[str] = []

    if df.empty:
        key = f"{prefix}/empty.parquet"
        upload_dataframe(df, key)
        return [key]

    if date_column and date_column in df.columns:
        data = df.copy()
        data[date_column] = pd.to_datetime(data[date_column])
        for date_value, part in data.groupby(data[date_column].dt.date, dropna=False):
            if pd.isna(date_value):
                key = f"{prefix}/date=unknown/data.parquet"
            else:
                key = f"{prefix}/date={date_value.isoformat()}/data.parquet"
            upload_dataframe(part, key)
            uploaded_keys.append(key)
    else:
        key = f"{prefix}/data.parquet"
        upload_dataframe(df, key)
        uploaded_keys.append(key)

    return uploaded_keys
