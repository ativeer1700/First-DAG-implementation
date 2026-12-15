"""Stage 2 Airflow DAG: Train model, apply quality & challenger-champion gates, and trigger inference (TaskFlow @dag)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.papermill.operators.papermill import PapermillOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, get_current_context, task

SRC_DIR = Path("/opt/airflow/src")
if not SRC_DIR.exists():
    SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_pipeline.config import resolve_path, sanitize_run_id  # noqa: E402

SAFE_RUN_ID = "{{ run_id | replace(':', '_') | replace('+', '_') | replace('.', '_') }}"
CONFIG_PATH_EXPR = "{{ (dag_run.conf.get('config_path') if dag_run and dag_run.conf else None) or params.config_path }}"
DB_PROFILE_EXPR = "{{ (dag_run.conf.get('db_profile') if dag_run and dag_run.conf else None) or params.db_profile or '' }}"
FEATURES_RUN_TS_EXPR = "{{ (dag_run.conf.get('artifact_run_ts') if dag_run and dag_run.conf else None) or '' }}"

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="02_train_model_dag",
    description="Standalone Stage 2: train RandomForest pipeline, enforce quality + challenger gates, and chain inference.",
    doc_md=(
        "### Stage 2 — Model Training & Quality Gate DAG\n"
        "Executes `notebooks/02_train_model.ipynb` via `PapermillOperator`. If a valid champion "
        "model is available and `trigger_inference_after=True`, triggers `03_inference_release_dag` "
        "with `skip_drift_retrigger=True`."
    ),
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    is_paused_upon_creation=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={
        "config_path": Param("/opt/airflow/config/config.yaml", type="string"),
        "db_profile": Param("", type="string"),
    },
    tags=["mlops", "training", "stage-2"],
)
def train_model_dag() -> None:
    train_and_evaluate = PapermillOperator(
        task_id="train_and_evaluate",
        input_nb="/opt/airflow/notebooks/02_train_model.ipynb",
        output_nb=f"/opt/airflow/outputs/02_train_model_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": CONFIG_PATH_EXPR,
            "run_ts": SAFE_RUN_ID,
            "db_profile": DB_PROFILE_EXPR,
            "features_run_ts": FEATURES_RUN_TS_EXPR,
            "gate_report_path": f"/opt/airflow/outputs/train_gate_{SAFE_RUN_ID}.json",
        },
    )

    @task.branch(task_id="branch_after_training")
    def branch_after_training() -> str:
        ctx = get_current_context()
        safe_run_id = sanitize_run_id(ctx["run_id"])
        gate_path = resolve_path(f"/opt/airflow/outputs/train_gate_{safe_run_id}.json")
        gate_report = json.loads(gate_path.read_text(encoding="utf-8"))

        champion_available = bool(gate_report.get("champion_available", False))
        dag_run = ctx.get("dag_run")
        conf = (dag_run.conf if dag_run else None) or {}
        trigger_inference_after = bool(conf.get("trigger_inference_after", False))

        if champion_available and trigger_inference_after:
            return "trigger_redeploy_inference"
        return "training_complete"

    trigger_redeploy_inference = TriggerDagRunOperator(
        task_id="trigger_redeploy_inference",
        trigger_dag_id="03_inference_release_dag",
        conf={
            "skip_drift_retrigger": True,
            "artifact_run_ts": FEATURES_RUN_TS_EXPR,
            "config_path": CONFIG_PATH_EXPR,
            "db_profile": DB_PROFILE_EXPR,
        },
        wait_for_completion=False,
        fail_when_dag_is_paused=True,
    )

    training_complete = EmptyOperator(task_id="training_complete")

    train_and_evaluate >> branch_after_training() >> [trigger_redeploy_inference, training_complete]


train_model_dag()
