"""Airflow 3.4 Listener Plugin: Git/GitHub notebook fetcher + full MLflow artifact & registry parity.

Intercepts every `PapermillOperator` execution with zero edits to `dags/*.py`:
- Fetches notebooks from Git/GitHub (pinned to exact `commit_sha` + `notebook_sha256`).
- Injects an ephemeral MLflow binding + optional `mlflow.autolog()` preamble on a temp copy.
- Logs `inputs/`, `notebooks/`, `logs/`, `outputs/`, `pickle_model/`, `model_weights_and_params/`,
  `model_metadata/`, `feature_importance/`, `shap/`, `environment/`, and parent `summary/`.
- Preserves 100% MLflow parity for self-contained notebooks: `features/`, `reference_baseline/`,
  `champion_challenger/`, Model Registry `@champion`/`@challenger`/`@previous_champion` aliases,
  `predictions/`, and `drift_logs/`.
"""

from __future__ import annotations

import csv
import json
import pickle
import shutil
import sys
import tempfile
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from airflow.listeners import hookimpl
from airflow.plugins_manager import AirflowPlugin

try:
    from airflow._shared.listeners.spec import taskinstance as _ti_spec  # noqa: F401
except ImportError:  # Local Airflow 3.0.x fallback for unit tests
    from airflow.listeners.spec import taskinstance as _ti_spec  # noqa: F401

SRC_DIR = Path("/opt/airflow/src")
if not SRC_DIR.exists():
    SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_pipeline.artifact_helpers import (  # noqa: E402
    collect_redacted_env_vars,
    collect_runtime_info,
    compute_shap_artifacts,
    diff_watch_dirs,
    export_notebook_html,
    extract_executed_notebook_logs,
    extract_model_weights_and_params,
    extract_rf_feature_importance,
    redact_config,
    sha256_file,
    snapshot_watch_dirs,
    write_requirements_snapshot,
)
from ml_pipeline.config import (  # noqa: E402
    get_mlflow_config,
    get_model_paths,
    get_run_paths,
    load_config,
    resolve_effective_run_ts,
    resolve_path,
    sanitize_run_id,
)
from ml_pipeline.git_notebook_loader import (  # noqa: E402
    fetch_notebook_from_git,
    prepare_temp_notebook_with_preamble,
)
from ml_pipeline.mlflow_tracking import (  # noqa: E402
    _ensure_experiment,
    _get_alias_version,
    _get_mlflow_modules,
    _mlflow_uri_scope,
    _sanitize_metric_name,
    get_or_create_pipeline_parent_run,
    is_mlflow_available,
    update_parent_run_summary,
)

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_RUNS: dict[tuple[str, str, str, int], dict[str, Any]] = {}
_PARENT_ARTIFACTS: dict[str, dict[str, Any]] = {}

_STAGE_MAP = {
    "01_features.ipynb": "01_features",
    "02_train_model.ipynb": "02_train_champion_challenger",
    "03_inference.ipynb": "03_inference",
    "04_release_and_monitor.ipynb": "04_drift_monitoring",
}


def _ti_key(task_instance: Any) -> tuple[str, str, str, int]:
    return (
        str(getattr(task_instance, "dag_id", "")),
        str(getattr(task_instance, "task_id", "")),
        str(getattr(task_instance, "run_id", "")),
        int(getattr(task_instance, "try_number", 1) or 1),
    )


def _is_papermill_task(task: Any) -> bool:
    return task is not None and type(task).__name__ == "PapermillOperator"


def _resolve_watch_dirs(cfg: dict[str, Any], git_cfg: dict[str, Any]) -> list[Path]:
    configured = git_cfg.get("watch_dirs")
    if configured:
        return [resolve_path(d) for d in configured]
    paths_cfg = cfg.get("paths") or {}
    return [
        resolve_path(paths_cfg.get("runs_dir", "/opt/airflow/data/runs")),
        resolve_path(paths_cfg.get("models_dir", "/opt/airflow/data/models")),
        resolve_path(paths_cfg.get("outputs_dir", "/opt/airflow/outputs")),
    ]


def _find_existing_stage_run(client: Any, exp_id: str, parent_ts: str, stage: str, stage_ts: str) -> str | None:
    try:
        runs = client.search_runs(
            experiment_ids=[exp_id],
            filter_string=(
                f"tags.pipeline_run_ts = '{parent_ts}' "
                f"and tags.pipeline_stage = '{stage}' "
                f"and tags.stage_run_ts = '{stage_ts}'"
            ),
            max_results=1,
            order_by=["attributes.start_time DESC"],
        )
        if runs:
            return str(runs[0].info.run_id)
    except Exception:
        pass
    return None


def _collect_existing_input_files(
    stage_name: str,
    cfg: dict[str, Any],
    profile_name: str,
    effective_ts: str,
    stage_ts: str,
) -> list[Path]:
    candidates: list[Path] = []
    run_paths = get_run_paths(cfg, profile_name, effective_ts)
    stage_paths = get_run_paths(cfg, profile_name, stage_ts)
    model_paths = get_model_paths(cfg, profile_name)
    if stage_name == "02_train_champion_challenger":
        candidates.extend([run_paths.train_features_file, model_paths.champion_model_file, model_paths.champion_metadata_file])
    elif stage_name == "03_inference":
        candidates.extend([run_paths.inference_features_file, model_paths.champion_model_file, model_paths.champion_metadata_file])
    elif stage_name == "04_drift_monitoring":
        candidates.extend(
            [
                stage_paths.staged_predictions_file,
                run_paths.inference_features_file,
                model_paths.champion_ref_features_file,
                model_paths.champion_ref_predictions_file,
                model_paths.champion_metadata_file,
            ]
        )
    return [p for p in candidates if p.is_file()]


def _relative_output_subpath(file_path: Path, watch_dirs: list[Path]) -> str:
    resolved = file_path.resolve()
    for base in watch_dirs:
        try:
            base_res = base.resolve()
            if base_res in resolved.parents:
                return f"{base_res.name}/{resolved.relative_to(base_res).as_posix()}"
        except Exception:
            continue
    return resolved.name


def _log_stage_01_parity(
    client: Any,
    run_id: str,
    cfg: dict[str, Any],
    profile_name: str,
    parent_ts: str,
    summary_path: Path,
    tmp_dir: Path,
) -> None:
    if not summary_path.is_file():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    class_counts = summary.get("class_counts") or {}
    tags = {
        "prediction_source": str(summary.get("prediction_source", "")),
        "prediction_target_table": str(summary.get("prediction_target_table", "")),
        "historical_tables": json.dumps(summary.get("historical_tables") or []),
    }
    params = {
        "profile": profile_name,
        "prediction_source": str(summary.get("prediction_source", "")),
        "prediction_target_table": str(summary.get("prediction_target_table", "")),
        "historical_tables": ",".join(summary.get("historical_tables") or []),
    }
    metrics = {
        "train_rows": float(summary.get("train_rows", 0)),
        "inference_rows": float(summary.get("inference_rows", 0)),
        "active_rows": float(summary.get("active_rows", 0)),
        "negative_class_count": float(class_counts.get("0", 0)),
        "positive_class_count": float(class_counts.get("1", 0)),
    }
    for k, v in tags.items():
        client.set_tag(run_id, k, v)
    for k, v in params.items():
        try:
            client.log_param(run_id, k, str(v)[:500])
        except Exception:
            pass
    for k, v in metrics.items():
        client.log_metric(run_id, _sanitize_metric_name(k), v)
    feat_dir = tmp_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary_path, feat_dir / "feature_split_summary.json")
    client.log_artifacts(run_id, str(feat_dir), artifact_path="features")
    update_parent_run_summary(
        cfg,
        profile_name,
        parent_ts,
        tags={
            "prediction_source": summary.get("prediction_source"),
            "prediction_target_table": summary.get("prediction_target_table"),
        },
    )


def _find_autologged_model_uri(client: Any, exp_id: str, run_id: str) -> tuple[str | None, str | None]:
    """Check MLflow 3.x LoggedModels created by `mlflow.autolog()` during this run."""
    try:
        if hasattr(client, "search_logged_models"):
            models = client.search_logged_models(
                experiment_ids=[exp_id],
                filter_string=f"source_run_id = '{run_id}'",
                max_results=5,
            )
            if models:
                m = models[0]
                return f"models:/{m.model_id}", str(m.model_id)
    except Exception:
        pass
    return None, None


def _log_stage_02_parity(
    mlflow: Any,
    mlflow_sklearn: Any,
    infer_signature: Any,
    client: Any,
    mlflow_cfg: Any,
    cfg: dict[str, Any],
    profile_name: str,
    exp_id: str,
    run_id: str,
    parent_ts: str,
    stage_ts: str,
    gate_report_path: Path | None,
    pipeline: Any | None,
    eval_df: pd.DataFrame | None,
    tmp_dir: Path,
) -> dict[str, Any]:
    if not gate_report_path or not gate_report_path.is_file():
        return {}
    report = json.loads(gate_report_path.read_text(encoding="utf-8"))
    metrics = report.get("metrics") or {}
    champion_metrics = report.get("champion_metrics")
    gate_metric = str(report.get("gate_metric", "f1_score"))
    min_gate_score = float(report.get("min_gate_score", 0.70))
    tolerance = float(report.get("champion_regression_tolerance", 0.02))
    passed_gate = bool(report.get("passed_gate", False))
    beats = bool(report.get("beats_or_matches_champion", False))
    promoted = bool(report.get("promoted", False))
    reg_name = mlflow_cfg.registered_model_name
    prior_champion_version = _get_alias_version(client, reg_name, "champion")

    if promoted:
        decision = "PROMOTED_TO_CHAMPION"
    elif not passed_gate:
        decision = "GATE_FAILED"
    else:
        decision = "KEPT_EXISTING_CHAMPION"

    challenger_score = float(metrics.get(gate_metric, 0.0))
    champion_score = float(champion_metrics[gate_metric]) if champion_metrics else None
    score_delta = round(challenger_score - champion_score, 6) if champion_score is not None else 0.0

    version_model_file = Path(str(report.get("version_model_file") or ""))
    champion_model_file = Path(str(report.get("champion_model_file") or ""))
    version_ref_features_file = Path(str(report.get("version_ref_features_file") or ""))
    version_ref_predictions_file = Path(str(report.get("version_ref_predictions_file") or ""))
    version_metadata_file = Path(str(report.get("version_metadata_file") or ""))

    run_tags = {
        "train_run_ts": stage_ts,
        "registered_model_name": reg_name,
        "promotion_decision": decision,
        "model_role": "champion" if promoted else "challenger_rejected",
        "previous_champion_version": f"v{prior_champion_version}" if prior_champion_version else "none",
        "local_pickle_path": str(champion_model_file if promoted else version_model_file),
        "pickle_artifact_path": "pickle_model/approved_model.pkl",
    }
    for k, v in run_tags.items():
        client.set_tag(run_id, k, v)

    profile_cfg = ((cfg.get("database") or {}).get("profiles") or {}).get(profile_name, {})
    model_cfg = profile_cfg.get("model") or {}
    run_params = {
        "profile": profile_name,
        "model_type": "RandomForestClassifier",
        "serialization_format": "pickle (.pkl)",
        "n_estimators": int(model_cfg.get("n_estimators", 200)),
        "max_depth": int(model_cfg.get("max_depth", 12)),
        "min_samples_leaf": int(model_cfg.get("min_samples_leaf", 1)),
        "class_weight": "balanced",
        "gate_metric": gate_metric,
        "min_gate_score": min_gate_score,
        "champion_regression_tolerance": tolerance,
        "train_rows": int(report.get("train_rows", 0)),
        "test_rows": int(report.get("test_rows", 0)),
    }
    for k, v in run_params.items():
        try:
            client.log_param(run_id, k, str(v)[:500])
        except Exception:
            pass

    run_metrics: dict[str, float] = {
        "accuracy": float(metrics.get("accuracy", 0.0)),
        "f1_score": float(metrics.get("f1_score", 0.0)),
        "roc_auc": float(metrics.get("roc_auc", 0.0)),
        "challenger_accuracy": float(metrics.get("accuracy", 0.0)),
        "challenger_f1_score": float(metrics.get("f1_score", 0.0)),
        "challenger_roc_auc": float(metrics.get("roc_auc", 0.0)),
        "gate_score_delta": float(score_delta),
        "passed_gate": 1.0 if passed_gate else 0.0,
        "beats_or_matches_champion": 1.0 if beats else 0.0,
        "promoted": 1.0 if promoted else 0.0,
    }
    if champion_metrics:
        run_metrics.update(
            {
                "champion_accuracy": float(champion_metrics.get("accuracy", 0.0)),
                "champion_f1_score": float(champion_metrics.get("f1_score", 0.0)),
                "champion_roc_auc": float(champion_metrics.get("roc_auc", 0.0)),
            }
        )
    for k, v in run_metrics.items():
        client.log_metric(run_id, _sanitize_metric_name(k), v)

    # Log reference_baseline/
    ref_dir = tmp_dir / "reference_baseline"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for rf in (version_ref_features_file, version_ref_predictions_file, version_metadata_file):
        if rf.is_file():
            shutil.copy2(rf, ref_dir / rf.name)
    if any(ref_dir.iterdir()):
        client.log_artifacts(run_id, str(ref_dir), artifact_path="reference_baseline")

    # Reuse autologged MLflow 3.x LoggedModel if present; otherwise log model explicitly.
    model_uri, logged_model_id = _find_autologged_model_uri(client, exp_id, run_id)
    if not model_uri and pipeline is not None:
        with _mlflow_uri_scope(mlflow_cfg.tracking_uri):
            with mlflow.start_run(run_id=run_id):
                kwargs: dict[str, Any] = {
                    "sk_model": pipeline,
                    "artifact_path": "model",
                    "serialization_format": mlflow_sklearn.SERIALIZATION_FORMAT_PICKLE,
                }
                if eval_df is not None and len(eval_df) > 0:
                    sample = eval_df.head(5)
                    preds = pipeline.predict(sample)
                    kwargs["signature"] = infer_signature(sample, preds)
                    kwargs["input_example"] = sample.head(3)
                model_info = mlflow_sklearn.log_model(**kwargs)
                model_uri = model_info.model_uri
                logged_model_id = getattr(model_info, "model_id", None)

    new_version = None
    active_champ_ver = f"v{prior_champion_version}" if prior_champion_version else "none"
    if model_uri:
        with _mlflow_uri_scope(mlflow_cfg.tracking_uri):
            mv = mlflow.register_model(model_uri=model_uri, name=reg_name)
        new_version = str(mv.version)

        client.set_model_version_tag(reg_name, new_version, "run_ts", stage_ts)
        client.set_model_version_tag(reg_name, new_version, "db_profile", profile_name)
        for mkey in ("accuracy", "f1_score", "roc_auc"):
            if mkey in metrics:
                client.set_model_version_tag(reg_name, new_version, mkey, str(metrics[mkey]))
        client.set_model_version_tag(reg_name, new_version, "promoted", str(promoted).lower())
        client.set_model_version_tag(reg_name, new_version, "local_pickle_path", str(version_model_file))
        client.set_model_version_tag(
            reg_name, new_version, "lifecycle_role", "champion" if promoted else "challenger_rejected"
        )
        client.set_registered_model_alias(reg_name, "challenger", new_version)
        if promoted:
            if prior_champion_version and prior_champion_version != new_version:
                client.set_registered_model_alias(reg_name, "previous_champion", prior_champion_version)
                client.set_model_version_tag(reg_name, prior_champion_version, "lifecycle_role", "retired_champion")
            client.set_registered_model_alias(reg_name, "champion", new_version)
            active_champ_ver = f"v{new_version}"

        client.set_tag(run_id, "challenger_model_version", f"v{new_version}")
        client.set_tag(run_id, "active_champion_version", active_champ_ver)
        client.set_tag(run_id, "mlflow_model_uri", f"models:/{reg_name}/{new_version}")

        # Log champion_challenger/ comparison JSON & CSV
        comp_dir = tmp_dir / "champion_challenger"
        comp_dir.mkdir(parents=True, exist_ok=True)
        comparison_payload = {
            "profile": profile_name,
            "registered_model_name": reg_name,
            "gate_metric": gate_metric,
            "min_gate_score": min_gate_score,
            "champion_regression_tolerance": tolerance,
            "challenger": {
                "version": f"v{new_version}",
                "run_ts": stage_ts,
                "mlflow_run_id": run_id,
                "metrics": metrics,
                "pickle_path": str(version_model_file),
            },
            "previous_champion": {
                "version": f"v{prior_champion_version}" if prior_champion_version else None,
                "metrics": champion_metrics,
            },
            "passed_gate": passed_gate,
            "beats_or_matches_champion": beats,
            "promoted": promoted,
            "promotion_decision": decision,
            "active_champion_version": active_champ_ver if active_champ_ver != "none" else None,
        }
        (comp_dir / "champion_vs_challenger_comparison.json").write_text(
            json.dumps(comparison_payload, indent=2), encoding="utf-8"
        )
        with (comp_dir / "champion_vs_challenger_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["role", "model_version", "accuracy", "f1_score", "roc_auc", "status"])
            if champion_metrics:
                writer.writerow(
                    [
                        "previous_champion",
                        f"v{prior_champion_version}" if prior_champion_version else "local_pkl",
                        champion_metrics.get("accuracy"),
                        champion_metrics.get("f1_score"),
                        champion_metrics.get("roc_auc"),
                        "retired" if promoted else "retained_champion",
                    ]
                )
            writer.writerow(
                [
                    "challenger",
                    f"v{new_version}",
                    metrics.get("accuracy"),
                    metrics.get("f1_score"),
                    metrics.get("roc_auc"),
                    decision.lower(),
                ]
            )
        client.log_artifacts(run_id, str(comp_dir), artifact_path="champion_challenger")

    update_parent_run_summary(
        cfg,
        profile_name,
        parent_ts,
        metrics={
            "latest_challenger_accuracy": float(metrics.get("accuracy", 0.0)),
            "latest_challenger_f1_score": float(metrics.get("f1_score", 0.0)),
            "latest_challenger_roc_auc": float(metrics.get("roc_auc", 0.0)),
        },
        tags={
            "registered_model_name": reg_name,
            "active_champion_version": active_champ_ver,
            "latest_challenger_version": f"v{new_version}" if new_version else "none",
            "promotion_decision": decision,
        },
    )

    return {
        "registered_model_name": reg_name,
        "mlflow_model_version": f"v{new_version}" if new_version else None,
        "champion_model_version": active_champ_ver,
        "mlflow_model_uri": f"models:/{reg_name}/{new_version}" if new_version else model_uri,
        "logged_model_id": logged_model_id,
        "promotion_decision": decision,
    }


def _log_stage_03_parity(
    client: Any,
    mlflow_cfg: Any,
    run_id: str,
    stage_ts: str,
    profile_name: str,
    summary_path: Path,
    tmp_dir: Path,
) -> None:
    if not summary_path.is_file():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    champ_ver = _get_alias_version(client, mlflow_cfg.registered_model_name, "champion")
    if champ_ver:
        summary["mlflow_model_version"] = f"v{champ_ver}"
        summary["model_source"] = "mlflow_registry_synced_pickle"
        summary["model_uri"] = f"models:/{mlflow_cfg.registered_model_name}@champion"
    pred_counts = summary.get("pred_counts") or {}
    tags = {
        "inference_run_ts": stage_ts,
        "model_version_used": str(summary.get("model_version", "")),
        "mlflow_model_version": str(summary.get("mlflow_model_version") or "local_pkl"),
        "model_source": str(summary.get("model_source", "")),
        "model_uri": str(summary.get("model_uri", "")),
        "prediction_source": str(summary.get("prediction_source", "")),
        "prediction_target_table": str(summary.get("prediction_target_table", "")),
    }
    params = {"profile": profile_name, **{k: v for k, v in tags.items() if k != "inference_run_ts"}}
    metrics = {
        "inference_rows": float(summary.get("rows", 0)),
        "mean_termination_probability": float(summary.get("mean_prob", 0.0)),
        "active_high_risk_count": float(summary.get("active_high_risk_count", 0)),
        "predicted_negative_count": float(pred_counts.get("0", 0)),
        "predicted_positive_count": float(pred_counts.get("1", 0)),
    }
    for k, v in tags.items():
        client.set_tag(run_id, k, v)
    for k, v in params.items():
        try:
            client.log_param(run_id, k, str(v)[:500])
        except Exception:
            pass
    for k, v in metrics.items():
        client.log_metric(run_id, _sanitize_metric_name(k), v)

    pred_dir = tmp_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / "inference_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    staged_file = Path(str(summary.get("staged_predictions_file") or ""))
    if staged_file.is_file():
        shutil.copy2(staged_file, pred_dir / "staged_predictions.parquet")
    client.log_artifacts(run_id, str(pred_dir), artifact_path="predictions")


def _log_stage_04_parity(
    client: Any,
    cfg: dict[str, Any],
    profile_name: str,
    run_id: str,
    parent_ts: str,
    stage_ts: str,
    drift_report_path: Path | None,
    tmp_dir: Path,
) -> None:
    if not drift_report_path or not drift_report_path.is_file():
        return
    drift_report = json.loads(drift_report_path.read_text(encoding="utf-8"))
    pred_drift = drift_report.get("prediction_drift") or {}
    num_details = drift_report.get("feature_details") or {}
    cat_details = drift_report.get("categorical_details") or {}

    drift_metrics: dict[str, float] = {
        "drift/max_ks_stat": float(drift_report.get("max_ks_stat", 0.0)),
        "drift/max_psi": float(drift_report.get("max_psi", 0.0)),
        "drift/max_js_distance": float(drift_report.get("max_js_distance", 0.0)),
        "drift/prediction_ks_stat": float(pred_drift.get("ks_stat", 0.0)),
        "drift/prediction_psi": float(pred_drift.get("psi", 0.0)),
        "drift/inference_rows": float(drift_report.get("inference_rows", 0)),
        "drift/total_drifted_features": float(
            len(drift_report.get("drifted_features") or []) + len(drift_report.get("drifted_categories") or [])
        ),
        "drift/drift_detected_flag": 1.0 if drift_report.get("drift_detected") else 0.0,
        "drift/prediction_drift_flag": 1.0 if drift_report.get("prediction_drift_detected") else 0.0,
    }
    for key in ("reference_mean_prob", "current_mean_prob", "reference_pos_rate", "current_pos_rate"):
        if key in pred_drift:
            drift_metrics[f"drift/{key}"] = float(pred_drift[key])
    for col, sd in num_details.items():
        prefix = f"drift/feature/{_sanitize_metric_name(col)}"
        for mkey in ("ks_stat", "p_value", "psi", "reference_mean", "current_mean"):
            if mkey in sd:
                drift_metrics[_sanitize_metric_name(f"{prefix}/{mkey}")] = float(sd[mkey])
    for col, sd in cat_details.items():
        prefix = f"drift/feature/{_sanitize_metric_name(col)}"
        for mkey in ("js_distance", "chi2_p_value", "psi", "unseen_share"):
            if mkey in sd:
                drift_metrics[_sanitize_metric_name(f"{prefix}/{mkey}")] = float(sd[mkey])

    tags = {
        "monitor_run_ts": stage_ts,
        "drift_detected": str(bool(drift_report.get("drift_detected"))).lower(),
        "prediction_drift_detected": str(bool(drift_report.get("prediction_drift_detected"))).lower(),
        "drifted_features": json.dumps(drift_report.get("drifted_features") or []),
        "drifted_categories": json.dumps(drift_report.get("drifted_categories") or []),
        "prediction_source": str(drift_report.get("prediction_source", "")),
        "prediction_target_table": str(drift_report.get("prediction_target_table", "")),
        "champion_model_version": str(drift_report.get("champion_model_version") or "unknown"),
    }
    for k, v in tags.items():
        client.set_tag(run_id, k, v)
    for k, v in {
        "profile": profile_name,
        "prediction_source": str(drift_report.get("prediction_source", "")),
        "prediction_target_table": str(drift_report.get("prediction_target_table", "")),
        "ks_stat_threshold": float(drift_report.get("ks_stat_threshold", 0.15)),
        "psi_threshold": float(drift_report.get("psi_threshold", 0.25)),
        "js_distance_threshold": float(drift_report.get("js_distance_threshold", 0.15)),
    }.items():
        try:
            client.log_param(run_id, k, str(v)[:500])
        except Exception:
            pass
    for k, v in drift_metrics.items():
        client.log_metric(run_id, _sanitize_metric_name(k), v)

    drift_dir = tmp_dir / "drift_logs"
    drift_dir.mkdir(parents=True, exist_ok=True)
    (drift_dir / "drift_status.json").write_text(json.dumps(drift_report, indent=2), encoding="utf-8")
    with (drift_dir / "numeric_feature_drift.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "ks_stat", "p_value", "psi", "reference_mean", "current_mean", "drifted"])
        for col, d in num_details.items():
            w.writerow([col, d.get("ks_stat"), d.get("p_value"), d.get("psi"), d.get("reference_mean"), d.get("current_mean"), d.get("drifted")])
    with (drift_dir / "categorical_feature_drift.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "js_distance", "chi2_stat", "chi2_p_value", "psi", "unseen_share", "drifted"])
        for col, d in cat_details.items():
            w.writerow([col, d.get("js_distance"), d.get("chi2_stat"), d.get("chi2_p_value"), d.get("psi"), d.get("unseen_share"), d.get("drifted")])
    (drift_dir / "drift_summary.txt").write_text(
        "\n".join(
            [
                f"Profile: {profile_name}",
                f"Run TS: {stage_ts}",
                f"Checked At: {drift_report.get('checked_at')}",
                f"Prediction Source: {drift_report.get('prediction_source')}",
                f"Target Table: {drift_report.get('prediction_target_table')}",
                f"Champion Model Version: {drift_report.get('champion_model_version') or 'unknown'}",
                f"Inference Rows: {drift_report.get('inference_rows')}",
                f"Drift Detected: {drift_report.get('drift_detected')}",
                f"Prediction Drift Detected: {drift_report.get('prediction_drift_detected')}",
                f"Max KS: {drift_report.get('max_ks_stat')} (threshold={drift_report.get('ks_stat_threshold')})",
                f"Max PSI: {drift_report.get('max_psi')} (threshold={drift_report.get('psi_threshold')})",
                f"Max JS: {drift_report.get('max_js_distance')} (threshold={drift_report.get('js_distance_threshold')})",
                f"Drifted Numeric Features: {drift_report.get('drifted_features')}",
                f"Drifted Categorical Features: {drift_report.get('drifted_categories')}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    client.log_artifacts(run_id, str(drift_dir), artifact_path="drift_logs")

    update_parent_run_summary(
        cfg,
        profile_name,
        parent_ts,
        metrics={
            "max_ks_stat": float(drift_report.get("max_ks_stat", 0.0)),
            "max_psi": float(drift_report.get("max_psi", 0.0)),
            "max_js_distance": float(drift_report.get("max_js_distance", 0.0)),
            "drift_detected_flag": 1.0 if drift_report.get("drift_detected") else 0.0,
        },
        tags={
            "drift_detected": str(bool(drift_report.get("drift_detected"))).lower(),
            "prediction_source": str(drift_report.get("prediction_source", "")),
            "prediction_target_table": str(drift_report.get("prediction_target_table", "")),
            "active_champion_version": str(drift_report.get("champion_model_version") or "unknown"),
        },
        terminate=not bool(drift_report.get("drift_detected", False)),
    )


def _update_parent_artifacts(
    client: Any,
    parent_run_id: str,
    parent_ts: str,
    stage_record: dict[str, Any],
    redacted_cfg: dict[str, Any],
    redacted_env: dict[str, Any],
    tmp_dir: Path,
) -> None:
    with _ACTIVE_LOCK:
        entry = _PARENT_ARTIFACTS.get(parent_run_id)
        if entry is None:
            entry = {"pipeline_run_ts": parent_ts, "stages": []}
            try:
                dl_dir = tmp_dir / "dl_parent"
                dl_dir.mkdir(parents=True, exist_ok=True)
                existing_file = client.download_artifacts(
                    parent_run_id, "summary/pipeline_summary.json", str(dl_dir)
                )
                loaded = json.loads(Path(existing_file).read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("stages"), list):
                    entry = loaded
            except Exception:
                pass
            _PARENT_ARTIFACTS[parent_run_id] = entry
        entry["stages"] = [
            s for s in entry["stages"]
            if not (s.get("stage") == stage_record.get("stage") and s.get("mlflow_run_id") == stage_record.get("mlflow_run_id"))
        ]
        entry["stages"].append(stage_record)
        snapshot = json.loads(json.dumps(entry))

    p_summary_dir = tmp_dir / "parent_summary"
    p_summary_dir.mkdir(parents=True, exist_ok=True)
    (p_summary_dir / "pipeline_summary.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    (p_summary_dir / "artifact_index.json").write_text(
        json.dumps(
            {
                "pipeline_run_ts": parent_ts,
                "runs": [
                    {
                        "stage": s["stage"],
                        "run_id": s["mlflow_run_id"],
                        "status": s["status"],
                        "artifact_folders": s["artifact_folders"],
                    }
                    for s in snapshot["stages"]
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    client.log_artifacts(parent_run_id, str(p_summary_dir), artifact_path="summary")

    p_cfg_dir = tmp_dir / "parent_config"
    p_cfg_dir.mkdir(parents=True, exist_ok=True)
    (p_cfg_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(redacted_cfg, sort_keys=False), encoding="utf-8")
    client.log_artifacts(parent_run_id, str(p_cfg_dir), artifact_path="config")

    p_env_dir = tmp_dir / "parent_env"
    p_env_dir.mkdir(parents=True, exist_ok=True)
    (p_env_dir / "env_vars_redacted.json").write_text(json.dumps(redacted_env, indent=2), encoding="utf-8")
    client.log_artifacts(parent_run_id, str(p_env_dir), artifact_path="environment")


def _finalize_task(task_instance: Any, status: str, error: Any = None) -> None:
    key = _ti_key(task_instance)
    with _ACTIVE_LOCK:
        state = _ACTIVE_RUNS.pop(key, None)
    if not state:
        return

    temp_dir: Path | None = state.get("temp_dir")
    try:
        client = state["client"]
        mlflow = state["mlflow"]
        mlflow_sklearn = state["mlflow_sklearn"]
        infer_signature = state["infer_signature"]
        mlflow_cfg = state["mlflow_cfg"]
        cfg = state["cfg"]
        profile_name = state["profile_name"]
        exp_id = state["exp_id"]
        run_id = state["mlflow_run_id"]
        parent_run_id = state["parent_run_id"]
        parent_ts = state["parent_ts"]
        stage_ts = state["stage_ts"]
        stage_name = state["stage_name"]
        notebook_stem = state["notebook_stem"]
        output_nb = Path(state["output_nb"])
        watch_dirs: list[Path] = state["watch_dirs"]
        pre_snapshot: dict[str, tuple[int, int]] = state["pre_snapshot"]
        provenance: dict[str, Any] = state["provenance"]
        parameters: dict[str, Any] = state["parameters"]
        redacted_cfg: dict[str, Any] = state["redacted_cfg"]
        redacted_env: dict[str, Any] = state["redacted_env"]
        artifact_folders = set(state.get("artifact_folders") or ["inputs", "environment"])

        with tempfile.TemporaryDirectory(prefix="mlf_post_") as post_tmp:
            tmp_dir = Path(post_tmp)

            # 1. Executed notebook + HTML + cell logs
            if output_nb.is_file():
                nb_dir = tmp_dir / "notebooks"
                nb_dir.mkdir(parents=True, exist_ok=True)
                exec_nb = nb_dir / f"{notebook_stem}_executed.ipynb"
                shutil.copy2(output_nb, exec_nb)
                export_notebook_html(exec_nb, nb_dir / f"{notebook_stem}_executed.html")
                client.log_artifacts(run_id, str(nb_dir), artifact_path="notebooks")
                artifact_folders.add("notebooks")

                logs_dir = tmp_dir / "logs"
                logs_dir.mkdir(parents=True, exist_ok=True)
                cell_summary, exec_log = extract_executed_notebook_logs(exec_nb)
                (logs_dir / "cell_outputs_summary.json").write_text(json.dumps(cell_summary, indent=2), encoding="utf-8")
                (logs_dir / "execution.log").write_text(exec_log, encoding="utf-8")
                if error is not None:
                    tb = "".join(traceback.format_exception(type(error), error, getattr(error, "__traceback__", None)))
                    (logs_dir / "error.json").write_text(
                        json.dumps({"error_type": type(error).__name__, "message": str(error), "traceback": tb}, indent=2),
                        encoding="utf-8",
                    )
                client.log_artifacts(run_id, str(logs_dir), artifact_path="logs")
                artifact_folders.add("logs")
            elif error is not None:
                logs_dir = tmp_dir / "logs"
                logs_dir.mkdir(parents=True, exist_ok=True)
                (logs_dir / "error.json").write_text(
                    json.dumps({"error_type": type(error).__name__, "message": str(error)}, indent=2),
                    encoding="utf-8",
                )
                client.log_artifacts(run_id, str(logs_dir), artifact_path="logs")
                artifact_folders.add("logs")

            # 2. Pre/post diff of watch_dirs -> outputs/
            post_snapshot = snapshot_watch_dirs(watch_dirs)
            changed_files = diff_watch_dirs(pre_snapshot, post_snapshot)
            resolved_out_nb = output_nb.resolve() if output_nb.exists() else None
            changed_output_files = [
                p for p in changed_files if p != resolved_out_nb and (temp_dir is None or temp_dir.resolve() not in p.parents)
            ]
            if changed_output_files:
                out_stage = tmp_dir / "outputs"
                for src in changed_output_files:
                    rel = _relative_output_subpath(src, watch_dirs)
                    dst = out_stage / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                client.log_artifacts(run_id, str(out_stage), artifact_path="outputs")
                artifact_folders.add("outputs")

            # 3. Inspect newly saved model (.pkl/.joblib) & run Stage-2/3/4/1 MLflow parity
            gate_report_path = resolve_path(parameters["gate_report_path"]) if parameters.get("gate_report_path") else None
            drift_report_path = resolve_path(parameters["drift_report_path"]) if parameters.get("drift_report_path") else None
            model_candidates = [p for p in changed_output_files if p.suffix.lower() in (".pkl", ".joblib")]
            selected_model_file: Path | None = None
            if gate_report_path and gate_report_path.is_file():
                gr = json.loads(gate_report_path.read_text(encoding="utf-8"))
                vmf = Path(str(gr.get("version_model_file") or ""))
                if vmf.is_file():
                    selected_model_file = vmf
            if selected_model_file is None and model_candidates:
                # Prefer versioned model file over champion copy if both changed
                versioned = [p for p in model_candidates if "versions" in p.parts]
                selected_model_file = versioned[0] if versioned else model_candidates[0]

            loaded_pipeline: Any | None = None
            eval_df: pd.DataFrame | None = None
            eval_ids: pd.Series | None = None
            profile_cfg = ((cfg.get("database") or {}).get("profiles") or {}).get(profile_name, {})
            prep_cfg = profile_cfg.get("preprocessing") or {}
            num_feats = list(prep_cfg.get("numeric_features") or [])
            cat_feats = list(prep_cfg.get("categorical_features") or [])

            if selected_model_file is not None and selected_model_file.is_file():
                with selected_model_file.open("rb") as fh:
                    loaded_pipeline = pickle.load(fh)
                # Resolve evaluation features for SHAP & model signature
                ref_cand = selected_model_file.parent / "reference_features.parquet"
                if ref_cand.is_file():
                    eval_df = pd.read_parquet(ref_cand)
                else:
                    train_cand = get_run_paths(cfg, profile_name, parent_ts).train_features_file
                    if train_cand.is_file():
                        full_train = pd.read_parquet(train_cand)
                        feat_cols = [c for c in (num_feats + cat_feats) if c in full_train.columns]
                        if feat_cols:
                            eval_df = full_train[feat_cols].copy()
                        id_col = prep_cfg.get("id_column")
                        if id_col and id_col in full_train.columns:
                            eval_ids = full_train[id_col]

            reg_info: dict[str, Any] = {}
            if status == "FINISHED":
                if stage_name == "01_features":
                    sum_file = get_run_paths(cfg, profile_name, stage_ts).run_dir / "feature_split_summary.json"
                    _log_stage_01_parity(client, run_id, cfg, profile_name, parent_ts, sum_file, tmp_dir)
                    artifact_folders.add("features")
                elif stage_name == "02_train_champion_challenger":
                    reg_info = _log_stage_02_parity(
                        mlflow,
                        mlflow_sklearn,
                        infer_signature,
                        client,
                        mlflow_cfg,
                        cfg,
                        profile_name,
                        exp_id,
                        run_id,
                        parent_ts,
                        stage_ts,
                        gate_report_path,
                        loaded_pipeline,
                        eval_df,
                        tmp_dir,
                    )
                    artifact_folders.update(["reference_baseline", "champion_challenger"])
                elif stage_name == "03_inference":
                    inf_sum = get_run_paths(cfg, profile_name, stage_ts).run_dir / "inference_summary.json"
                    _log_stage_03_parity(client, mlflow_cfg, run_id, stage_ts, profile_name, inf_sum, tmp_dir)
                    artifact_folders.add("predictions")
                elif stage_name == "04_drift_monitoring":
                    _log_stage_04_parity(client, cfg, profile_name, run_id, parent_ts, stage_ts, drift_report_path, tmp_dir)
                    artifact_folders.add("drift_logs")

            # 4. Rich model artifact bundles (pickle, checksum, weights/params, metadata, FI, SHAP)
            if selected_model_file is not None and loaded_pipeline is not None:
                pkl_dir = tmp_dir / "pickle_model"
                pkl_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(selected_model_file, pkl_dir / selected_model_file.name)
                checksum = sha256_file(selected_model_file)
                (pkl_dir / "model_checksum.json").write_text(
                    json.dumps(
                        {
                            "file": selected_model_file.name,
                            "sha256": checksum,
                            "bytes": selected_model_file.stat().st_size,
                            "mlflow_model_uri": reg_info.get("mlflow_model_uri"),
                            "mlflow_model_version": reg_info.get("mlflow_model_version"),
                            "logged_model_id": reg_info.get("logged_model_id"),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                client.log_artifacts(run_id, str(pkl_dir), artifact_path="pickle_model")
                artifact_folders.add("pickle_model")

                params_d, fitted_d = extract_model_weights_and_params(loaded_pipeline)
                wp_dir = tmp_dir / "model_weights_and_params"
                wp_dir.mkdir(parents=True, exist_ok=True)
                (wp_dir / "model_params.json").write_text(json.dumps(params_d, indent=2), encoding="utf-8")
                (wp_dir / "model_fitted_weights.json").write_text(json.dumps(fitted_d, indent=2), encoding="utf-8")
                client.log_artifacts(run_id, str(wp_dir), artifact_path="model_weights_and_params")
                artifact_folders.add("model_weights_and_params")

                fi_payload = extract_rf_feature_importance(loaded_pipeline, num_feats, cat_feats)
                if fi_payload is not None:
                    fi_dir = tmp_dir / "feature_importance"
                    fi_dir.mkdir(parents=True, exist_ok=True)
                    (fi_dir / "feature_importance.json").write_text(json.dumps(fi_payload, indent=2), encoding="utf-8")
                    client.log_artifacts(run_id, str(fi_dir), artifact_path="feature_importance")
                    artifact_folders.add("feature_importance")

                meta_src = selected_model_file.parent / "model_metadata.json"
                meta_payload = json.loads(meta_src.read_text(encoding="utf-8")) if meta_src.is_file() else {}
                meta_payload.update(
                    {
                        "mlflow_run_id": run_id,
                        "mlflow_parent_run_id": parent_run_id,
                        "git_commit_sha": provenance.get("commit_sha"),
                        "notebook_sha256": provenance.get("notebook_sha256"),
                        "model_sha256": checksum,
                        "mlflow_model_version": reg_info.get("mlflow_model_version"),
                        "mlflow_model_uri": reg_info.get("mlflow_model_uri"),
                    }
                )
                meta_dir = tmp_dir / "model_metadata"
                meta_dir.mkdir(parents=True, exist_ok=True)
                (meta_dir / "model_metadata.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
                client.log_artifacts(run_id, str(meta_dir), artifact_path="model_metadata")
                artifact_folders.add("model_metadata")

                if eval_df is not None and len(eval_df) > 0:
                    shap_dir = tmp_dir / "shap"
                    compute_shap_artifacts(
                        loaded_pipeline,
                        eval_df,
                        shap_dir,
                        numeric_features=num_feats,
                        categorical_features=cat_feats,
                        id_series=eval_ids,
                    )
                    client.log_artifacts(run_id, str(shap_dir), artifact_path="shap")
                    artifact_folders.add("shap")

            # 5. Terminate child run and update parent summary artifacts
            client.set_tag(run_id, "task_status", status)
            client.set_terminated(run_id, status=status)
            _update_parent_artifacts(
                client,
                parent_run_id,
                parent_ts,
                {
                    "stage": stage_name,
                    "task_id": state["task_id"],
                    "mlflow_run_id": run_id,
                    "status": status,
                    "git_commit_sha": provenance.get("commit_sha"),
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "artifact_folders": sorted(artifact_folders),
                },
                redacted_cfg,
                redacted_env,
                tmp_dir,
            )
    except Exception as exc:
        print(f"[mlflow-plugin] WARNING: post-execution artifact logging failed: {exc}")
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


class MLflowGitNotebookListener:
    """Airflow 3.4 listener wrapping every PapermillOperator with Git fetch + MLflow artifacts."""

    @hookimpl
    def on_task_instance_running(self, previous_state: Any, task_instance: Any) -> None:
        task = getattr(task_instance, "task", None)
        if not _is_papermill_task(task):
            return

        temp_dir: Path | None = None
        try:
            params = dict(getattr(task, "parameters", None) or {})
            config_path = str(params.get("config_path") or "/opt/airflow/config/config.yaml")
            db_profile = str(params.get("db_profile") or "").strip() or None
            cfg, profile_name, _ = load_config(config_path, db_profile=db_profile)
            git_cfg = dict(cfg.get("git_notebooks") or {})
            git_enabled = bool(git_cfg.get("enabled", False))
            mlflow_cfg = get_mlflow_config(cfg, profile_name)

            orig_input_nb = resolve_path(str(task.input_nb))
            notebook_name = orig_input_nb.name
            notebook_stem = orig_input_nb.stem
            stage_name = _STAGE_MAP.get(notebook_name, notebook_stem)
            output_nb = resolve_path(str(task.output_nb))

            stage_ts = sanitize_run_id(str(params.get("run_ts") or getattr(task_instance, "run_id", "manual")))
            parent_raw = str(params.get("features_run_ts") or "").strip() or stage_ts
            parent_ts = sanitize_run_id(parent_raw)
            effective_ts = resolve_effective_run_ts(cfg, profile_name, parent_ts)

            temp_dir = Path(tempfile.mkdtemp(prefix=f"git_nb_{notebook_stem}_"))

            # Fetch notebook from Git/GitHub if enabled
            provenance: dict[str, Any] = {
                "source": "local",
                "notebook_name": notebook_name,
                "local_path": str(orig_input_nb),
                "notebook_sha256": sha256_file(orig_input_nb) if orig_input_nb.is_file() else None,
            }
            fetched_nb = orig_input_nb
            git_fetch_error: dict[str, Any] | None = None
            if git_enabled:
                allow_local_git = bool(git_cfg.get("allow_local_git", False))
                try:
                    fetched_nb, provenance = fetch_notebook_from_git(
                        notebook_name, git_cfg, temp_dir / "clone", allow_local_git=allow_local_git
                    )
                    provenance["git_fetch_status"] = "OK"
                except Exception as exc:
                    git_fetch_error = {
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "notebook_name": notebook_name,
                        "fallback_to_local": bool(git_cfg.get("fallback_to_local", True)),
                    }
                    provenance["git_fetch_status"] = "FAILED"
                    provenance["git_fetch_error"] = str(exc)
                    if bool(git_cfg.get("fallback_to_local", True)):
                        fetched_nb = orig_input_nb
                        provenance["source"] = "local_fallback"
                    else:
                        print(f"[mlflow-plugin] ERROR: Git fetch failed with fallback_to_local=false: {exc}")

            if not is_mlflow_available(mlflow_cfg):
                if git_enabled and fetched_nb != orig_input_nb:
                    task.input_nb = str(fetched_nb)
                return

            resolved = get_or_create_pipeline_parent_run(mlflow_cfg, run_ts=parent_ts, profile_name=profile_name)
            if not resolved:
                return
            exp_id, parent_run_id = resolved
            mlflow, mlflow_sklearn, infer_signature, client = _get_mlflow_modules(mlflow_cfg)

            run_id = _find_existing_stage_run(client, exp_id, parent_ts, stage_name, stage_ts)
            if not run_id:
                run = client.create_run(
                    experiment_id=exp_id,
                    run_name=f"{stage_name}__{stage_ts}",
                    tags={
                        "mlflow.parentRunId": parent_run_id,
                        "pipeline_stage": stage_name,
                        "pipeline_run_ts": parent_ts,
                        "stage_run_ts": stage_ts,
                        "db_profile": profile_name,
                        "airflow_dag_id": str(getattr(task_instance, "dag_id", "")),
                        "airflow_task_id": str(getattr(task_instance, "task_id", "")),
                        "git_source": str(provenance.get("source", "local")),
                        "git_fetch_status": str(provenance.get("git_fetch_status", "LOCAL")),
                        "git_commit_sha": str(provenance.get("commit_sha") or ""),
                        "mlflow.runName": f"{stage_name}__{stage_ts}",
                    },
                )
                run_id = str(run.info.run_id)
            else:
                client.set_tag(run_id, "git_fetch_status", str(provenance.get("git_fetch_status", "LOCAL")))
                if provenance.get("commit_sha"):
                    client.set_tag(run_id, "git_commit_sha", str(provenance["commit_sha"]))

            redacted_cfg = redact_config(cfg)
            redacted_env = collect_redacted_env_vars()
            artifact_folders = ["inputs", "environment"]

            # Upload inputs/ and environment/ immediately before execution
            with tempfile.TemporaryDirectory(prefix="mlf_pre_") as pre_tmp:
                pre_dir = Path(pre_tmp)
                in_dir = pre_dir / "inputs"
                in_dir.mkdir(parents=True, exist_ok=True)
                if fetched_nb.is_file():
                    shutil.copy2(fetched_nb, in_dir / "source_notebook.ipynb")
                (in_dir / "git_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
                (in_dir / "parameters.json").write_text(json.dumps(params, indent=2, default=str), encoding="utf-8")
                (in_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(redacted_cfg, sort_keys=False), encoding="utf-8")
                for existing_in in _collect_existing_input_files(stage_name, cfg, profile_name, effective_ts, stage_ts):
                    shutil.copy2(existing_in, in_dir / existing_in.name)
                client.log_artifacts(run_id, str(in_dir), artifact_path="inputs")

                env_dir = pre_dir / "environment"
                env_dir.mkdir(parents=True, exist_ok=True)
                (env_dir / "env_vars_redacted.json").write_text(json.dumps(redacted_env, indent=2), encoding="utf-8")
                (env_dir / "runtime_info.json").write_text(json.dumps(collect_runtime_info(), indent=2), encoding="utf-8")
                write_requirements_snapshot(env_dir / "requirements_snapshot.txt")
                client.log_artifacts(run_id, str(env_dir), artifact_path="environment")

                if git_fetch_error is not None:
                    err_dir = pre_dir / "logs"
                    err_dir.mkdir(parents=True, exist_ok=True)
                    (err_dir / "git_fetch_error.json").write_text(json.dumps(git_fetch_error, indent=2), encoding="utf-8")
                    client.log_artifacts(run_id, str(err_dir), artifact_path="logs")
                    artifact_folders.append("logs")

            # Prepare temp notebook copy with ephemeral MLflow binding + autolog cell
            inject_preamble = bool(git_cfg.get("inject_mlflow_preamble", True))
            enable_autolog = bool(git_cfg.get("enable_mlflow_autolog", True))
            if inject_preamble and fetched_nb.is_file():
                exec_input_nb = temp_dir / f"wrapped_{notebook_name}"
                prepare_temp_notebook_with_preamble(
                    fetched_nb,
                    exec_input_nb,
                    tracking_uri=mlflow_cfg.tracking_uri,
                    run_id=run_id,
                    enable_autolog=enable_autolog,
                )
                task.input_nb = str(exec_input_nb)
            elif fetched_nb != orig_input_nb:
                task.input_nb = str(fetched_nb)

            watch_dirs = _resolve_watch_dirs(cfg, git_cfg)
            pre_snapshot = snapshot_watch_dirs(watch_dirs)

            with _ACTIVE_LOCK:
                _ACTIVE_RUNS[_ti_key(task_instance)] = {
                    "client": client,
                    "mlflow": mlflow,
                    "mlflow_sklearn": mlflow_sklearn,
                    "infer_signature": infer_signature,
                    "mlflow_cfg": mlflow_cfg,
                    "cfg": cfg,
                    "profile_name": profile_name,
                    "exp_id": exp_id,
                    "mlflow_run_id": run_id,
                    "parent_run_id": parent_run_id,
                    "parent_ts": parent_ts,
                    "stage_ts": stage_ts,
                    "stage_name": stage_name,
                    "task_id": str(getattr(task_instance, "task_id", "")),
                    "notebook_stem": notebook_stem,
                    "output_nb": str(output_nb),
                    "watch_dirs": watch_dirs,
                    "pre_snapshot": pre_snapshot,
                    "provenance": provenance,
                    "parameters": params,
                    "redacted_cfg": redacted_cfg,
                    "redacted_env": redacted_env,
                    "temp_dir": temp_dir,
                    "artifact_folders": artifact_folders,
                }
        except Exception as exc:
            print(f"[mlflow-plugin] WARNING: on_task_instance_running failed: {exc}")
            if temp_dir is not None and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    @hookimpl
    def on_task_instance_success(self, previous_state: Any, task_instance: Any) -> None:
        _finalize_task(task_instance, status="FINISHED", error=None)

    @hookimpl
    def on_task_instance_failed(self, previous_state: Any, task_instance: Any, error: Any = None) -> None:
        _finalize_task(task_instance, status="FAILED", error=error)

    @hookimpl
    def on_dag_run_success(self, dag_run: Any, msg: str = "") -> None:
        self._finalize_dag_run(dag_run, status="FINISHED")

    @hookimpl
    def on_dag_run_failed(self, dag_run: Any, msg: str = "") -> None:
        self._finalize_dag_run(dag_run, status="FAILED")

    @staticmethod
    def _finalize_dag_run(dag_run: Any, status: str) -> None:
        try:
            conf = dict(getattr(dag_run, "conf", None) or {})
            config_path = str(conf.get("config_path") or "/opt/airflow/config/config.yaml")
            db_profile = str(conf.get("db_profile") or "").strip() or None
            if not resolve_path(config_path).exists():
                return
            cfg, profile_name, _ = load_config(config_path, db_profile=db_profile)
            mlflow_cfg = get_mlflow_config(cfg, profile_name)
            if not is_mlflow_available(mlflow_cfg):
                return
            raw_run_ts = str(conf.get("artifact_run_ts") or getattr(dag_run, "run_id", "")).strip()
            if not raw_run_ts:
                return
            resolved = get_or_create_pipeline_parent_run(mlflow_cfg, run_ts=raw_run_ts, profile_name=profile_name)
            if not resolved:
                return
            _, parent_run_id = resolved
            _, _, _, client = _get_mlflow_modules(mlflow_cfg)
            client.set_terminated(parent_run_id, status=status)
        except Exception:
            pass


class MLflowGitNotebookPlugin(AirflowPlugin):
    """Registers the Git notebook + MLflow artifact listener plugin."""

    name = "mlflow_git_notebook_plugin"
    listeners = [MLflowGitNotebookListener()]
