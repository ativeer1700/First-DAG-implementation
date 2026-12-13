"""Stages 3 & 4 Airflow DAG: Batch inference, Postgres release, and KS drift retraining loop."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.papermill.operators.papermill import PapermillOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, get_current_context, task

SAFE_RUN_ID = "{{ run_id | replace(':', '_') | replace('+', '_') | replace('.', '_') }}"

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="03_inference_release_dag",
    description="Run batch inference, release predictions to ml-postgres, and monitor feature drift.",
    doc_md=(
        "### Stages 3 & 4 — Inference, Release & Self-Healing Drift Monitoring DAG\n"
        "Triggered automatically by `02_train_model_dag` (or manually to score and monitor drift).\n"
        "1. `run_inference`: Executes `notebooks/03_inference.ipynb` with sanity checks.\n"
        "2. `release_and_monitor`: Executes `notebooks/04_release_and_monitor.ipynb` to publish "
        "`ml_predictions` and run 2-sample KS tests against `reference_features.parquet`.\n"
        "3. `evaluate_drift_branch`: Triggers `02_train_model_dag` (`trigger_inference_after=True`) "
        "when drift is detected unless `skip_drift_retrigger=True` is set."
    ),
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    is_paused_upon_creation=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["mlops", "inference", "drift-monitoring", "stage-3", "stage-4"],
) as dag:
    run_inference = PapermillOperator(
        task_id="run_inference",
        input_nb="/opt/airflow/notebooks/03_inference.ipynb",
        output_nb=f"/opt/airflow/outputs/03_inference_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": "/opt/airflow/config/config.yaml",
            "run_ts": SAFE_RUN_ID,
        },
    )

    release_and_monitor = PapermillOperator(
        task_id="release_and_monitor",
        input_nb="/opt/airflow/notebooks/04_release_and_monitor.ipynb",
        output_nb=f"/opt/airflow/outputs/04_release_and_monitor_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": "/opt/airflow/config/config.yaml",
            "run_ts": SAFE_RUN_ID,
            "drift_report_path": f"/opt/airflow/outputs/drift_status_{SAFE_RUN_ID}.json",
        },
    )

    @task.branch(task_id="evaluate_drift_branch")
    def evaluate_drift_branch() -> str:
        ctx = get_current_context()
        safe_run_id = ctx["run_id"].replace(":", "_").replace("+", "_").replace(".", "_")
        drift_path = Path(f"/opt/airflow/outputs/drift_status_{safe_run_id}.json")
        drift_report = json.loads(drift_path.read_text(encoding="utf-8"))

        drift_detected = bool(drift_report.get("drift_detected", False))
        dag_run = ctx.get("dag_run")
        conf = (dag_run.conf if dag_run else None) or {}
        skip_drift_retrigger = bool(conf.get("skip_drift_retrigger", False))

        if drift_detected and not skip_drift_retrigger:
            return "trigger_retraining_pipeline"
        return "drift_within_threshold"

    # skip_drift_retrigger on the redeploy run prevents infinite retraining loops.
    trigger_retraining_pipeline = TriggerDagRunOperator(
        task_id="trigger_retraining_pipeline",
        trigger_dag_id="02_train_model_dag",
        conf={"trigger_inference_after": True},
        wait_for_completion=False,
        fail_when_dag_is_paused=True,
    )

    drift_within_threshold = EmptyOperator(task_id="drift_within_threshold")

    branch_task = evaluate_drift_branch()
    (
        run_inference
        >> release_and_monitor
        >> branch_task
        >> [trigger_retraining_pipeline, drift_within_threshold]
    )
