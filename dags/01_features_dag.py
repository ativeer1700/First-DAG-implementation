"""Stage 1 Airflow DAG: Preflight DB, extract/engineer features, and trigger training (TaskFlow @dag)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.exceptions import AirflowFailException
from airflow.providers.papermill.operators.papermill import PapermillOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, get_current_context, task

SRC_DIR = Path("/opt/airflow/src")
if not SRC_DIR.exists():
    SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_pipeline.db import SourceTableError, bootstrap_and_preflight  # noqa: E402

SAFE_RUN_ID = "{{ run_id | replace(':', '_') | replace('+', '_') | replace('.', '_') }}"
CONFIG_PATH_EXPR = "{{ params.config_path }}"
DB_PROFILE_EXPR = "{{ params.db_profile or '' }}"
INFERENCE_TABLE_EXPR = "{{ params.inference_table or '' }}"

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="01_features_dag",
    description="Standalone Stage 1: preflight DB, extract/engineer features, and trigger 02 -> 03.",
    doc_md=(
        "### Stage 1 — Feature Engineering DAG\n"
        "Validates DB connectivity and populated source table (fails safely if missing or empty), "
        "executes `notebooks/01_features.ipynb`, and triggers "
        "`02_train_model_dag` with `artifact_run_ts` and `db_profile`."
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
        "inference_table": Param("", type="string"),
    },
    tags=["mlops", "features", "stage-1"],
)
def features_dag() -> None:
    @task(task_id="preflight_and_bootstrap")
    def preflight_and_bootstrap() -> dict:
        ctx = get_current_context()
        params = ctx.get("params") or {}
        config_path = str(params.get("config_path") or "/opt/airflow/config/config.yaml")
        db_profile = str(params.get("db_profile") or "").strip() or None
        inference_table = str(params.get("inference_table") or "").strip() or None
        try:
            summary = bootstrap_and_preflight(
                config_path=config_path,
                db_profile=db_profile,
                inference_table=inference_table,
            )
        except SourceTableError as exc:
            raise AirflowFailException(str(exc)) from exc
        print(f"Preflight summary: {json.dumps(summary, indent=2)}")
        return summary

    extract_and_engineer_features = PapermillOperator(
        task_id="extract_and_engineer_features",
        input_nb="/opt/airflow/notebooks/01_features.ipynb",
        output_nb=f"/opt/airflow/outputs/01_features_{SAFE_RUN_ID}.ipynb",
        kernel_name="python3",
        parameters={
            "config_path": CONFIG_PATH_EXPR,
            "run_ts": SAFE_RUN_ID,
            "db_profile": DB_PROFILE_EXPR,
            "inference_table": INFERENCE_TABLE_EXPR,
        },
    )

    trigger_train_model = TriggerDagRunOperator(
        task_id="trigger_train_model",
        trigger_dag_id="02_train_model_dag",
        conf={
            "trigger_inference_after": True,
            "artifact_run_ts": SAFE_RUN_ID,
            "config_path": CONFIG_PATH_EXPR,
            "db_profile": DB_PROFILE_EXPR,
        },
        wait_for_completion=False,
        fail_when_dag_is_paused=True,
    )

    preflight_and_bootstrap() >> extract_and_engineer_features >> trigger_train_model


features_dag()
