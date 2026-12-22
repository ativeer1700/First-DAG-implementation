"""Unified One-Click End-to-End Continuous ML & Drift Pipeline DAG (TaskFlow @dag)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.exceptions import AirflowFailException
from airflow.providers.papermill.operators.papermill import PapermillOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import Param, dag, get_current_context, task, task_group

SRC_DIR = Path("/opt/airflow/src")
if not SRC_DIR.exists():
    SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_pipeline.config import (  # noqa: E402
    get_model_paths,
    load_config,
    resolve_path,
    sanitize_run_id,
)
from ml_pipeline.db import SourceTableError, bootstrap_and_preflight  # noqa: E402
from ml_pipeline.retention import cleanup_old_artifacts  # noqa: E402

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
    dag_id="00_full_pipeline_dag",
    description="One-click end-to-end CT pipeline: DB bootstrap, features, inference, drift monitor & auto-retrain.",
    doc_md=(
        "### Unified One-Click Continuous Training & Drift Pipeline (with MLflow)\n"
        "Reads `database.active` from `config/config.yaml` and runs the full ML lifecycle in one DAG Run:\n"
        "1. `preflight_and_bootstrap`: Connects to active DB, verifies the raw source table, auto-discovers any unlabeled monthly input table with empty attrition slots (or respects `params.inference_table`), and falls back to a clean 80/20 holdout split (`split_80_20`) when all data is historical.\n"
        "2. `stage_1_features`: Executes `notebooks/01_features.ipynb`, writes `train_features.parquet` and `inference_features.parquet`, and logs Stage 1 under a shared parent MLflow run.\n"
        "3. `check_champion_exists`: If no `.pkl` champion exists (or `force_retrain=True`), runs `stage_2_initial_train`, evaluates challenger vs. champion, saves `approved_model.pkl`, and registers `@champion` / `@challenger` in MLflow Model Registry.\n"
        "4. `stage_3_inference`: Loads `@champion` from MLflow Registry (with local `.pkl` fallback) and scores `inference_features.parquet`.\n"
        "5. `stage_4_release_and_monitor`: Writes predictions **in-place** into the monthly `inference_table` (or to `ml_predictions` in `split_80_20` mode) and logs KS/PSI/JS/Chi2/Prediction drift to both Postgres and MLflow (`drift_logs/`).\n"
        "6. `stage_5_drift_retrain`: On drift, retrains challenger strictly on historical `train_features.parquet`, compares against `@champion` in MLflow, and redeploys if promoted.\n"
        "7. `cleanup_artifacts`: Prunes stale run folders and output notebooks."
    ),
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    is_paused_upon_creation=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={
        "config_path": Param(
            "/opt/airflow/config/config.yaml",
            type="string",
            description="Path to config.yaml containing database.active and profiles.",
        ),
        "db_profile": Param(
            "",
            type="string",
            description="Optional DB profile override; leave blank to use database.active in config.yaml.",
        ),
        "inference_table": Param(
            "",
            type="string",
            description="Optional monthly/unlabeled input table name in the active DB; leave blank to auto-discover or use 80/20 split.",
        ),
        "force_retrain": Param(
            False,
            type="boolean",
            description="Force retraining before scoring/monitoring even when a champion model already exists.",
        ),
    },
    tags=["mlops", "one-click", "continuous-training", "drift-monitoring"],
)
def full_pipeline_dag() -> None:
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

    @task_group(group_id="stage_1_features")
    def stage_1_features():
        return PapermillOperator(
            task_id="extract_and_engineer_features",
            input_nb="/opt/airflow/notebooks/01_features.ipynb",
            output_nb=f"/opt/airflow/outputs/full_01_features_{SAFE_RUN_ID}.ipynb",
            kernel_name="python3",
            parameters={
                "config_path": CONFIG_PATH_EXPR,
                "run_ts": SAFE_RUN_ID,
                "db_profile": DB_PROFILE_EXPR,
                "inference_table": INFERENCE_TABLE_EXPR,
            },
        )

    @task.branch(task_id="check_champion_exists")
    def check_champion_exists() -> str:
        ctx = get_current_context()
        params = ctx.get("params") or {}
        config_path = str(params.get("config_path") or "/opt/airflow/config/config.yaml")
        db_profile = str(params.get("db_profile") or "").strip() or None
        force_retrain = bool(params.get("force_retrain", False))

        cfg, profile_name, _ = load_config(config_path, db_profile=db_profile)
        model_paths = get_model_paths(cfg, profile_name)
        has_champion = (
            model_paths.champion_model_file.exists()
            and model_paths.champion_ref_features_file.exists()
        )
        if not has_champion or force_retrain:
            return "stage_2_initial_train.train_and_evaluate"
        return "use_existing_champion"

    @task_group(group_id="stage_2_initial_train")
    def stage_2_initial_train():
        train_and_evaluate = PapermillOperator(
            task_id="train_and_evaluate",
            input_nb="/opt/airflow/notebooks/02_train_model.ipynb",
            output_nb=f"/opt/airflow/outputs/full_02_train_model_{SAFE_RUN_ID}.ipynb",
            kernel_name="python3",
            parameters={
                "config_path": CONFIG_PATH_EXPR,
                "run_ts": SAFE_RUN_ID,
                "db_profile": DB_PROFILE_EXPR,
                "features_run_ts": SAFE_RUN_ID,
                "gate_report_path": f"/opt/airflow/outputs/full_train_gate_{SAFE_RUN_ID}.json",
            },
        )

        @task.branch(task_id="evaluate_gate_branch")
        def evaluate_gate_branch() -> str:
            ctx = get_current_context()
            safe_id = sanitize_run_id(ctx["run_id"])
            gate_file = resolve_path(f"/opt/airflow/outputs/full_train_gate_{safe_id}.json")
            gate_report = json.loads(gate_file.read_text(encoding="utf-8"))
            if bool(gate_report.get("champion_available", False)):
                return "stage_3_inference.run_inference"
            return "training_gate_blocked"

        gate_branch = evaluate_gate_branch()
        train_and_evaluate >> gate_branch
        return train_and_evaluate, gate_branch

    @task(task_id="training_gate_blocked")
    def training_gate_blocked() -> None:
        raise AirflowFailException(
            "Initial model failed quality gate and no prior champion model exists to score with."
        )

    @task_group(group_id="stage_3_inference")
    def stage_3_inference():
        return PapermillOperator(
            task_id="run_inference",
            input_nb="/opt/airflow/notebooks/03_inference.ipynb",
            output_nb=f"/opt/airflow/outputs/full_03_inference_{SAFE_RUN_ID}.ipynb",
            kernel_name="python3",
            trigger_rule="none_failed_min_one_success",
            parameters={
                "config_path": CONFIG_PATH_EXPR,
                "run_ts": SAFE_RUN_ID,
                "db_profile": DB_PROFILE_EXPR,
                "features_run_ts": SAFE_RUN_ID,
            },
        )

    @task_group(group_id="stage_4_release_and_monitor")
    def stage_4_release_and_monitor():
        release_and_monitor = PapermillOperator(
            task_id="release_and_monitor",
            input_nb="/opt/airflow/notebooks/04_release_and_monitor.ipynb",
            output_nb=f"/opt/airflow/outputs/full_04_release_and_monitor_{SAFE_RUN_ID}.ipynb",
            kernel_name="python3",
            parameters={
                "config_path": CONFIG_PATH_EXPR,
                "run_ts": SAFE_RUN_ID,
                "db_profile": DB_PROFILE_EXPR,
                "features_run_ts": SAFE_RUN_ID,
                "drift_report_path": f"/opt/airflow/outputs/full_drift_status_{SAFE_RUN_ID}.json",
            },
        )

        @task.branch(task_id="evaluate_drift_branch")
        def evaluate_drift_branch() -> str:
            ctx = get_current_context()
            safe_id = sanitize_run_id(ctx["run_id"])
            drift_file = resolve_path(f"/opt/airflow/outputs/full_drift_status_{safe_id}.json")
            drift_report = json.loads(drift_file.read_text(encoding="utf-8"))
            if bool(drift_report.get("drift_detected", False)):
                return "stage_5_drift_retrain.retrain_on_drift"
            return "drift_within_threshold"

        drift_branch = evaluate_drift_branch()
        release_and_monitor >> drift_branch
        return release_and_monitor, drift_branch

    @task_group(group_id="stage_5_drift_retrain")
    def stage_5_drift_retrain():
        retrain_on_drift = PapermillOperator(
            task_id="retrain_on_drift",
            input_nb="/opt/airflow/notebooks/02_train_model.ipynb",
            output_nb=f"/opt/airflow/outputs/full_05_retrain_{SAFE_RUN_ID}.ipynb",
            kernel_name="python3",
            parameters={
                "config_path": CONFIG_PATH_EXPR,
                "run_ts": f"{SAFE_RUN_ID}__drift_retrain",
                "db_profile": DB_PROFILE_EXPR,
                "features_run_ts": SAFE_RUN_ID,
                "gate_report_path": f"/opt/airflow/outputs/full_retrain_gate_{SAFE_RUN_ID}.json",
            },
        )

        @task.branch(task_id="evaluate_retrain_branch")
        def evaluate_retrain_branch() -> str:
            ctx = get_current_context()
            safe_id = sanitize_run_id(ctx["run_id"])
            gate_file = resolve_path(f"/opt/airflow/outputs/full_retrain_gate_{safe_id}.json")
            gate_report = json.loads(gate_file.read_text(encoding="utf-8"))
            if bool(gate_report.get("promoted", False)):
                return "stage_5_drift_retrain.redeploy_inference"
            return "stage_5_drift_retrain.retrain_not_promoted"

        retrain_branch = evaluate_retrain_branch()
        retrain_not_promoted = EmptyOperator(task_id="retrain_not_promoted")

        redeploy_inference = PapermillOperator(
            task_id="redeploy_inference",
            input_nb="/opt/airflow/notebooks/03_inference.ipynb",
            output_nb=f"/opt/airflow/outputs/full_05_redeploy_inference_{SAFE_RUN_ID}.ipynb",
            kernel_name="python3",
            parameters={
                "config_path": CONFIG_PATH_EXPR,
                "run_ts": f"{SAFE_RUN_ID}__drift_retrain",
                "db_profile": DB_PROFILE_EXPR,
                "features_run_ts": SAFE_RUN_ID,
            },
        )

        redeploy_release = PapermillOperator(
            task_id="redeploy_release_and_monitor",
            input_nb="/opt/airflow/notebooks/04_release_and_monitor.ipynb",
            output_nb=f"/opt/airflow/outputs/full_05_redeploy_release_{SAFE_RUN_ID}.ipynb",
            kernel_name="python3",
            parameters={
                "config_path": CONFIG_PATH_EXPR,
                "run_ts": f"{SAFE_RUN_ID}__drift_retrain",
                "db_profile": DB_PROFILE_EXPR,
                "features_run_ts": SAFE_RUN_ID,
                "drift_report_path": f"/opt/airflow/outputs/full_redeploy_drift_{SAFE_RUN_ID}.json",
            },
        )

        retrain_on_drift >> retrain_branch >> [redeploy_inference, retrain_not_promoted]
        redeploy_inference >> redeploy_release
        return retrain_on_drift, retrain_not_promoted, redeploy_release

    @task(task_id="cleanup_artifacts", trigger_rule="none_failed_min_one_success")
    def cleanup_artifacts_task() -> dict:
        ctx = get_current_context()
        params = ctx.get("params") or {}
        config_path = str(params.get("config_path") or "/opt/airflow/config/config.yaml")
        db_profile = str(params.get("db_profile") or "").strip() or None
        return cleanup_old_artifacts(config_path=config_path, db_profile=db_profile)

    preflight = preflight_and_bootstrap()
    extract_features = stage_1_features()
    champion_check = check_champion_exists()
    use_existing_champion = EmptyOperator(task_id="use_existing_champion")
    train_and_evaluate, gate_branch = stage_2_initial_train()
    gate_blocked = training_gate_blocked()
    run_inference = stage_3_inference()
    release_and_monitor, drift_branch = stage_4_release_and_monitor()
    drift_within_threshold = EmptyOperator(task_id="drift_within_threshold")
    retrain_on_drift, retrain_not_promoted, redeploy_release = stage_5_drift_retrain()
    cleanup = cleanup_artifacts_task()

    preflight >> extract_features >> champion_check
    champion_check >> [train_and_evaluate, use_existing_champion]
    gate_branch >> [run_inference, gate_blocked]
    use_existing_champion >> run_inference
    run_inference >> release_and_monitor
    drift_branch >> [retrain_on_drift, drift_within_threshold]
    [drift_within_threshold, redeploy_release, retrain_not_promoted] >> cleanup


full_pipeline_dag()
