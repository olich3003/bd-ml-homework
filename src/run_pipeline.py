from __future__ import annotations

from etl.export_to_minio import main as export_to_minio
from marts.build_marts import main as build_marts
from ml.train_debit_model import main as train_debit_model


def main() -> None:
    print("Step 1/3: export source tables to MinIO")
    export_to_minio()

    print("Step 2/3: build analytical marts")
    build_marts()

    print("Step 3/3: train debit forecast model")
    train_debit_model()

    print("Pipeline finished successfully")


if __name__ == "__main__":
    main()
