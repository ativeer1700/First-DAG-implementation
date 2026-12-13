"""Stage 1 Airflow DAG: Extract raw employee data, build Parquet features, and trigger training."""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.providers.papermill.operators.papermill import PapermillOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG

SAFE_RUN_ID = "{{ run_id | replace(':', '_') | replace('+', '_') | replace('.', '_') }}"

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="01_features_dag",
    description="Pipeline entry point: extract raw data, build features, and trigger 02 -> 03.",
    doc_md=(
        "### Stage 1 — Feature Engineering DAG (Pipeline Entry Point)\n"
        "Triggering this DAG runs the full pipeline in sequence (`01` → `02` → `03`):\n"
        "1. `extract_and_engineer_features`: Executes `notebooks/01_features.ipynb` via `PapermillOperator` "
        "to query `raw_employee_terminations`, deduplicate to the latest employee snapshot, "
        "drop leakage columns, engineer `hire_age`, and write `/opt/airflow/data/features/latest_features.parquet`.\n"
        "2. `trigger_train_model`: Triggers `02_train_model_dag` with `conf={'trigger_inference_after': True}` "
        "so training automatically chains into `03_inference_release_dag` when the quality gate passes."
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

    trigger_train_model = TriggerDagRunOperator(
        task_id="trigger_train_model",
        trigger_dag_id="02_train_model_dag",
        conf={"trigger_inference_after": True},
        wait_for_completion=False,
        fail_when_dag_is_paused=True,
    )

    extract_and_engineer_features >> trigger_train_model
