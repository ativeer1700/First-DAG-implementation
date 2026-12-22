"""Stages 3 & 4 Airflow DAG: Batch inference, idempotent DB release, and multi-modal drift loop (TaskFlow @dag)."""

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
    dag_id="03_inference_release_dag",
    description="Standalone Stages 3 & 4: batch inference, idempotent DB release, and drift-triggered retraining.",
    doc_md=(
        "### Stages 3 & 4 — Inference, In-Place Release & Self-Healing Drift Monitoring DAG\n"
        "1. `run_inference`: Executes `notebooks/03_inference.ipynb`, loading `@champion` from MLflow Model Registry "
        "(with local `approved_model.pkl` fallback) and running output sanity assertions.\n"
        "2. `release_and_monitor`: Executes `notebooks/04_release_and_monitor.ipynb` to publish predictions "
        "(in-place into the discovered/selected monthly `inference_table` or `ml_predictions` in 80/20 mode) "
        "and log KS/PSI/JS/Chi2/Prediction drift to Postgres and MLflow (`drift_logs/`).\n"
        "3. `evaluate_drift_branch`: Triggers `02_train_model_dag` (`trigger_inference_after=True`) "
        "when drift is detected unless `skip_drift_retrigger=True`."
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
    tags=["mlops", "inference", "drift-monitoring", "stage-3", "stage-4"],
)
def inference_release_dag() -> None:
    run_inference = PapermillOperator(
        task_id="run_inference",
        input_nb="/opt/airflow/notebooks/03_inference.ipynb",
        output_nb=f"/opt/airflow/outputs/03_inference_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": CONFIG_PATH_EXPR,
            "run_ts": SAFE_RUN_ID,
            "db_profile": DB_PROFILE_EXPR,
            "features_run_ts": FEATURES_RUN_TS_EXPR,
        },
    )

    release_and_monitor = PapermillOperator(
        task_id="release_and_monitor",
        input_nb="/opt/airflow/notebooks/04_release_and_monitor.ipynb",
        output_nb=f"/opt/airflow/outputs/04_release_and_monitor_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": CONFIG_PATH_EXPR,
            "run_ts": SAFE_RUN_ID,
            "db_profile": DB_PROFILE_EXPR,
            "features_run_ts": FEATURES_RUN_TS_EXPR,
            "drift_report_path": f"/opt/airflow/outputs/drift_status_{SAFE_RUN_ID}.json",
        },
    )

    @task.branch(task_id="evaluate_drift_branch")
    def evaluate_drift_branch() -> str:
        ctx = get_current_context()
        safe_run_id = sanitize_run_id(ctx["run_id"])
        drift_path = resolve_path(f"/opt/airflow/outputs/drift_status_{safe_run_id}.json")
        drift_report = json.loads(drift_path.read_text(encoding="utf-8"))

        drift_detected = bool(drift_report.get("drift_detected", False))
        dag_run = ctx.get("dag_run")
        conf = (dag_run.conf if dag_run else None) or {}
        skip_drift_retrigger = bool(conf.get("skip_drift_retrigger", False))

        if drift_detected and not skip_drift_retrigger:
            return "trigger_retraining_pipeline"
        return "drift_within_threshold"

    trigger_retraining_pipeline = TriggerDagRunOperator(
        task_id="trigger_retraining_pipeline",
        trigger_dag_id="02_train_model_dag",
        conf={
            "trigger_inference_after": True,
            "artifact_run_ts": FEATURES_RUN_TS_EXPR,
            "config_path": CONFIG_PATH_EXPR,
            "db_profile": DB_PROFILE_EXPR,
        },
        wait_for_completion=False,
        fail_when_dag_is_paused=True,
    )

    drift_within_threshold = EmptyOperator(task_id="drift_within_threshold")

    (
        run_inference
        >> release_and_monitor
        >> evaluate_drift_branch()
        >> [trigger_retraining_pipeline, drift_within_threshold]
    )


inference_release_dag()
