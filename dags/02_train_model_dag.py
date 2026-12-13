"""Stage 2 Airflow DAG: Train model, apply F1 quality gate, and optionally trigger inference."""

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
    dag_id="02_train_model_dag",
    description="Train RandomForest pipeline, enforce F1 quality gate, and redeploy on drift retrains.",
    doc_md=(
        "### Stage 2 — Model Training & Quality Gate DAG\n"
        "Triggered automatically by `01_features_dag` (or by `03_inference_release_dag` on drift). "
        "Executes `notebooks/02_train_model.ipynb` via `PapermillOperator`. If the quality gate passes "
        "and `dag_run.conf.get('trigger_inference_after')` is `True`, triggers `03_inference_release_dag` "
        "with `conf={'skip_drift_retrigger': True}` to re-score and redeploy without re-triggering training."
    ),
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    is_paused_upon_creation=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["mlops", "training", "stage-2"],
) as dag:
    train_and_evaluate = PapermillOperator(
        task_id="train_and_evaluate",
        input_nb="/opt/airflow/notebooks/02_train_model.ipynb",
        output_nb=f"/opt/airflow/outputs/02_train_model_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": "/opt/airflow/config/config.yaml",
            "run_ts": SAFE_RUN_ID,
            "gate_report_path": f"/opt/airflow/outputs/train_gate_{SAFE_RUN_ID}.json",
        },
    )

    @task.branch(task_id="branch_after_training")
    def branch_after_training() -> str:
        ctx = get_current_context()
        safe_run_id = ctx["run_id"].replace(":", "_").replace("+", "_").replace(".", "_")
        gate_path = Path(f"/opt/airflow/outputs/train_gate_{safe_run_id}.json")
        gate_report = json.loads(gate_path.read_text(encoding="utf-8"))

        passed_gate = bool(gate_report.get("passed_gate", False))
        dag_run = ctx.get("dag_run")
        conf = (dag_run.conf if dag_run else None) or {}
        trigger_inference_after = bool(conf.get("trigger_inference_after", False))

        if passed_gate and trigger_inference_after:
            return "trigger_redeploy_inference"
        return "training_complete"

    # Wait=False lets this training run finish cleanly while downstream inference queues/starts.
    trigger_redeploy_inference = TriggerDagRunOperator(
        task_id="trigger_redeploy_inference",
        trigger_dag_id="03_inference_release_dag",
        conf={"skip_drift_retrigger": True},
        wait_for_completion=False,
        fail_when_dag_is_paused=True,
    )

    training_complete = EmptyOperator(task_id="training_complete")

    branch_task = branch_after_training()
    train_and_evaluate >> branch_task >> [trigger_redeploy_inference, training_complete]
