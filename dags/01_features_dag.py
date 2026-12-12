"""Stage 1 Airflow DAG: Extract raw employee data and build clean Parquet features."""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.providers.papermill.operators.papermill import PapermillOperator
from airflow.sdk import DAG

SAFE_RUN_ID = "{{ run_id | replace(':', '_') | replace('+', '_') | replace('.', '_') }}"

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="01_features_dag",
    description="Extract raw employee data from ml-postgres and generate clean feature Parquet.",
    doc_md=(
        "### Stage 1 — Feature Engineering DAG\n"
        "Executes `notebooks/01_features.ipynb` via `PapermillOperator` to query "
        "`raw_employee_terminations`, deduplicate to the latest employee snapshot, "
        "drop leakage columns, engineer `hire_age`, and write `/opt/airflow/data/features/latest_features.parquet`."
    ),
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["mlops", "features", "stage-1"],
) as dag:
    extract_and_engineer_features = PapermillOperator(
        task_id="extract_and_engineer_features",
        input_nb="/opt/airflow/notebooks/01_features.ipynb",
        output_nb=f"/opt/airflow/outputs/01_features_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": "/opt/airflow/config/config.yaml",
            "run_ts": SAFE_RUN_ID,
        },
    )
