"""MLflow experiment tracking, Model Registry (@champion/@challenger), and drift logging."""

from __future__ import annotations

import csv
import json
import os
import pickle
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from ml_pipeline.config import MLflowConfig, get_mlflow_config, sanitize_run_id

_SAFE_METRIC_RE = re.compile(r"[^A-Za-z0-9_.\- /]+")


def _sanitize_metric_name(name: str) -> str:
    cleaned = _SAFE_METRIC_RE.sub("_", str(name).strip())
    return cleaned[:250] or "metric"


def _is_http_uri(tracking_uri: str) -> bool:
    return tracking_uri.startswith(("http://", "https://"))


def _probe_http_health(tracking_uri: str, timeout_sec: float) -> bool:
    base = tracking_uri.rstrip("/")
    for endpoint in (f"{base}/health", f"{base}/api/2.0/mlflow/experiments/search?max_results=1"):
        try:
            req = urllib.request.Request(endpoint, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if 200 <= getattr(resp, "status", 200) < 400:
                    return True
        except urllib.error.HTTPError as exc:
            # A structured HTTP response (e.g., 400/405) proves the server is reachable.
            if exc.code < 500:
                return True
        except Exception:
            continue
    return False


def is_mlflow_available(mlflow_cfg: MLflowConfig) -> bool:
    """Return True when MLflow is enabled and reachable within the configured timeout."""
    if not mlflow_cfg.enabled:
        return False

    if _is_http_uri(mlflow_cfg.tracking_uri):
        ok = _probe_http_health(mlflow_cfg.tracking_uri, timeout_sec=min(float(mlflow_cfg.request_timeout_sec), 3.0))
        if not ok:
            msg = f"MLflow tracking server unreachable at {mlflow_cfg.tracking_uri}"
            if mlflow_cfg.strict:
                raise RuntimeError(msg)
            print(f"[mlflow] WARNING: {msg}; continuing with local pickle artifacts.")
        return ok
    return True


@contextmanager
def _mlflow_uri_scope(tracking_uri: str) -> Iterator[None]:
    """Temporarily bind MLflow's global tracking URI without leaking env state across calls."""
    import mlflow

    prev_env = os.environ.get("MLFLOW_TRACKING_URI")
    prev_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    try:
        yield
    finally:
        mlflow.set_tracking_uri(prev_uri)
        if prev_env is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = prev_env


def _get_mlflow_modules(mlflow_cfg: MLflowConfig):
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", str(mlflow_cfg.request_timeout_sec))
    os.environ.setdefault("MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", "false")
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=mlflow_cfg.tracking_uri)
    return mlflow, mlflow.sklearn, infer_signature, client


def _ensure_experiment(client: Any, experiment_name: str, tracking_uri: str = "") -> str:
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        artifact_location = os.environ.get("MLFLOW_ARTIFACT_ROOT", "").strip() or None
        if not artifact_location and tracking_uri.startswith("sqlite:///"):
            db_path = Path(tracking_uri[len("sqlite:///") :])
            artifact_location = str((db_path.parent / "artifacts").resolve())
        return str(client.create_experiment(experiment_name, artifact_location=artifact_location))
    if getattr(exp, "lifecycle_stage", "active") == "deleted":
        client.restore_experiment(exp.experiment_id)
    return str(exp.experiment_id)


def _find_parent_run_id(client: Any, experiment_id: str, safe_ts: str) -> str | None:
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.pipeline_run_ts = '{safe_ts}' and tags.is_pipeline_parent = 'true'"
        ),
        max_results=1,
        order_by=["attributes.start_time DESC"],
    )
    if runs:
        return str(runs[0].info.run_id)
    return None


def get_or_create_pipeline_parent_run(
    mlflow_cfg: MLflowConfig,
    run_ts: str,
    profile_name: str,
    extra_tags: dict[str, Any] | None = None,
) -> tuple[str, str] | None:
    """Resolve or create the parent MLflow run linking all Airflow stages of a run_ts."""
    if not is_mlflow_available(mlflow_cfg):
        return None
    _, _, _, client = _get_mlflow_modules(mlflow_cfg)
    exp_id = _ensure_experiment(client, mlflow_cfg.experiment_name, mlflow_cfg.tracking_uri)
    safe_ts = sanitize_run_id(run_ts)

    existing_id = _find_parent_run_id(client, exp_id, safe_ts)
    if existing_id:
        if extra_tags:
            for k, v in extra_tags.items():
                if v is not None:
                    client.set_tag(existing_id, str(k), str(v))
        return exp_id, existing_id

    tags = {
        "pipeline_run_ts": safe_ts,
        "is_pipeline_parent": "true",
        "db_profile": profile_name,
        "orchestrator": "apache-airflow",
        "mlflow.runName": f"pipeline__{safe_ts}",
    }
    if extra_tags:
        for k, v in extra_tags.items():
            if v is not None:
                tags[str(k)] = str(v)

    run = client.create_run(experiment_id=exp_id, tags=tags, run_name=f"pipeline__{safe_ts}")
    return exp_id, str(run.info.run_id)


def update_parent_run_summary(
    cfg: dict[str, Any],
    profile_name: str,
    run_ts: str,
    metrics: dict[str, float] | None = None,
    tags: dict[str, Any] | None = None,
    terminate: bool = False,
) -> None:
    """Update tags, metrics, and optional terminal status on the pipeline parent MLflow run."""
    mlflow_cfg = get_mlflow_config(cfg, profile_name)
    resolved = get_or_create_pipeline_parent_run(mlflow_cfg, run_ts=run_ts, profile_name=profile_name)
    if not resolved:
        return
    _, parent_run_id = resolved
    _, _, _, client = _get_mlflow_modules(mlflow_cfg)
    if metrics:
        for k, v in metrics.items():
            if v is not None:
                client.log_metric(parent_run_id, _sanitize_metric_name(k), float(v))
    if tags:
        for k, v in tags.items():
            if v is not None:
                client.set_tag(parent_run_id, str(k), str(v))
    if terminate:
        client.set_terminated(parent_run_id, status="FINISHED")


def _get_alias_version(client: Any, model_name: str, alias: str) -> str | None:
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
        return str(mv.version)
    except Exception:
        return None


def log_features_run(
    cfg: dict[str, Any],
    profile_name: str,
    run_ts: str,
    summary: dict[str, Any],
) -> dict[str, Any] | None:
    """Log Stage 1 feature extraction & split provenance under the pipeline parent run."""
    mlflow_cfg = get_mlflow_config(cfg, profile_name)
    resolved = get_or_create_pipeline_parent_run(
        mlflow_cfg,
        run_ts=run_ts,
        profile_name=profile_name,
        extra_tags={
            "prediction_source": summary.get("prediction_source"),
            "prediction_target_table": summary.get("prediction_target_table"),
        },
    )
    if not resolved:
        return None

    exp_id, parent_run_id = resolved
    mlflow, _, _, _ = _get_mlflow_modules(mlflow_cfg)
    safe_ts = sanitize_run_id(run_ts)
    class_counts = summary.get("class_counts") or {}

    with _mlflow_uri_scope(mlflow_cfg.tracking_uri):
        with mlflow.start_run(
            experiment_id=exp_id,
            run_name=f"01_features__{safe_ts}",
            tags={
                "mlflow.parentRunId": parent_run_id,
                "pipeline_stage": "01_features",
                "pipeline_run_ts": safe_ts,
                "db_profile": profile_name,
                "prediction_source": str(summary.get("prediction_source", "")),
                "prediction_target_table": str(summary.get("prediction_target_table", "")),
                "historical_tables": json.dumps(summary.get("historical_tables") or []),
            },
        ) as run:
            mlflow.log_params(
                {
                    "profile": profile_name,
                    "prediction_source": str(summary.get("prediction_source", "")),
                    "prediction_target_table": str(summary.get("prediction_target_table", "")),
                    "historical_tables": ",".join(summary.get("historical_tables") or []),
                }
            )
            mlflow.log_metrics(
                {
                    "train_rows": float(summary.get("train_rows", 0)),
                    "inference_rows": float(summary.get("inference_rows", 0)),
                    "active_rows": float(summary.get("active_rows", 0)),
                    "negative_class_count": float(class_counts.get("0", 0)),
                    "positive_class_count": float(class_counts.get("1", 0)),
                }
            )
            with tempfile.TemporaryDirectory() as tmp:
                summary_file = Path(tmp) / "feature_split_summary.json"
                summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(summary_file), artifact_path="features")
            run_id = str(run.info.run_id)

    return {
        "mlflow_experiment_id": exp_id,
        "mlflow_parent_run_id": parent_run_id,
        "mlflow_run_id": run_id,
    }


def _build_rf_feature_importance(
    pipeline: Any,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> dict[str, Any] | None:
    """Extract RandomForest Gini importances mapped to both encoded and original feature names."""
    if hasattr(pipeline, "named_steps"):
        classifier = pipeline.named_steps.get("classifier")
        preprocessor = pipeline.named_steps.get("preprocessor")
    else:
        classifier = pipeline
        preprocessor = None

    importances = getattr(classifier, "feature_importances_", None)
    if importances is None:
        return None
    values = [float(v) for v in importances]

    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        raw_names = [str(n) for n in preprocessor.get_feature_names_out()]
    elif hasattr(classifier, "feature_names_in_"):
        raw_names = [str(n) for n in classifier.feature_names_in_]
    else:
        raw_names = [f"feature_{i}" for i in range(len(values))]

    if len(raw_names) != len(values):
        raw_names = [f"feature_{i}" for i in range(len(values))]

    encoded_pairs = sorted(zip(raw_names, values), key=lambda kv: kv[1], reverse=True)
    encoded_features = {name: round(val, 6) for name, val in encoded_pairs}

    num_set = set(numeric_features or [])
    cat_sorted = sorted(categorical_features or [], key=len, reverse=True)
    grouped_totals: dict[str, float] = {}
    for raw_name, val in zip(raw_names, values):
        prefix, rest = raw_name.split("__", 1) if "__" in raw_name else ("", raw_name)
        if prefix == "num" or rest in num_set:
            orig = rest
        else:
            orig = next((c for c in cat_sorted if rest == c or rest.startswith(f"{c}_")), rest)
        grouped_totals[orig] = grouped_totals.get(orig, 0.0) + val

    grouped_pairs = sorted(grouped_totals.items(), key=lambda kv: kv[1], reverse=True)
    grouped_by_feature = {name: round(val, 6) for name, val in grouped_pairs}

    return {
        "model_type": type(classifier).__name__,
        "importance_type": "gini_mean_decrease_impurity",
        "grouped_by_feature": grouped_by_feature,
        "encoded_features": encoded_features,
    }


def log_and_register_training_run(
    cfg: dict[str, Any],
    profile_name: str,
    run_ts: str,
    parent_run_ts: str,
    pipeline: Any,
    X_train_sample: pd.DataFrame,
    y_pred_sample: Any,
    metrics: dict[str, float],
    champion_metrics: dict[str, float] | None,
    gate_metric: str,
    min_gate_score: float,
    tolerance: float,
    passed_gate: bool,
    beats_or_matches_champion: bool,
    promoted: bool,
    model_params: dict[str, Any],
    version_model_file: Path,
    version_ref_features_file: Path,
    version_ref_predictions_file: Path,
    version_metadata_file: Path,
    champion_model_file: Path,
    train_rows: int,
    test_rows: int,
) -> dict[str, Any] | None:
    """Log training, champion-vs-challenger comparison, pickle artifact, and register aliases."""
    mlflow_cfg = get_mlflow_config(cfg, profile_name)
    resolved = get_or_create_pipeline_parent_run(
        mlflow_cfg,
        run_ts=parent_run_ts,
        profile_name=profile_name,
    )
    if not resolved:
        return None

    exp_id, parent_run_id = resolved
    mlflow, mlflow_sklearn, infer_signature, client = _get_mlflow_modules(mlflow_cfg)
    safe_ts = sanitize_run_id(run_ts)
    reg_name = mlflow_cfg.registered_model_name
    prior_champion_version = _get_alias_version(client, reg_name, "champion")

    if promoted:
        decision = "PROMOTED_TO_CHAMPION"
    elif not passed_gate:
        decision = "GATE_FAILED"
    else:
        decision = "KEPT_EXISTING_CHAMPION"

    challenger_score = float(metrics[gate_metric])
    champion_score = float(champion_metrics[gate_metric]) if champion_metrics else None
    score_delta = (
        round(challenger_score - champion_score, 6) if champion_score is not None else 0.0
    )

    run_metrics: dict[str, float] = {
        "accuracy": float(metrics["accuracy"]),
        "f1_score": float(metrics["f1_score"]),
        "roc_auc": float(metrics["roc_auc"]),
        "challenger_accuracy": float(metrics["accuracy"]),
        "challenger_f1_score": float(metrics["f1_score"]),
        "challenger_roc_auc": float(metrics["roc_auc"]),
        "gate_score_delta": float(score_delta),
        "passed_gate": 1.0 if passed_gate else 0.0,
        "beats_or_matches_champion": 1.0 if beats_or_matches_champion else 0.0,
        "promoted": 1.0 if promoted else 0.0,
    }
    if champion_metrics:
        run_metrics.update(
            {
                "champion_accuracy": float(champion_metrics["accuracy"]),
                "champion_f1_score": float(champion_metrics["f1_score"]),
                "champion_roc_auc": float(champion_metrics["roc_auc"]),
            }
        )

    signature = infer_signature(X_train_sample, y_pred_sample)

    with _mlflow_uri_scope(mlflow_cfg.tracking_uri):
        with mlflow.start_run(
            experiment_id=exp_id,
            run_name=f"02_train_champion_challenger__{safe_ts}",
            tags={
                "mlflow.parentRunId": parent_run_id,
                "pipeline_stage": "02_train_champion_challenger",
                "pipeline_run_ts": sanitize_run_id(parent_run_ts),
                "train_run_ts": safe_ts,
                "db_profile": profile_name,
                "registered_model_name": reg_name,
                "promotion_decision": decision,
                "model_role": "champion" if promoted else "challenger_rejected",
                "previous_champion_version": (
                    f"v{prior_champion_version}" if prior_champion_version else "none"
                ),
                "local_pickle_path": str(champion_model_file if promoted else version_model_file),
                "pickle_artifact_path": "pickle_model/approved_model.pkl",
            },
        ) as run:
            mlflow.log_params(
                {
                    "profile": profile_name,
                    "model_type": "RandomForestClassifier",
                    "serialization_format": "pickle (.pkl)",
                    "n_estimators": int(model_params.get("n_estimators", 200)),
                    "max_depth": int(model_params.get("max_depth", 12)),
                    "min_samples_leaf": int(model_params.get("min_samples_leaf", 1)),
                    "class_weight": "balanced",
                    "gate_metric": gate_metric,
                    "min_gate_score": min_gate_score,
                    "champion_regression_tolerance": tolerance,
                    "train_rows": train_rows,
                    "test_rows": test_rows,
                }
            )
            mlflow.log_metrics(run_metrics)

            model_info = mlflow_sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format=mlflow_sklearn.SERIALIZATION_FORMAT_PICKLE,
                signature=signature,
                input_example=X_train_sample.head(3),
            )
            mlflow.log_artifact(str(version_model_file), artifact_path="pickle_model")
            mlflow.log_artifact(str(version_ref_features_file), artifact_path="reference_baseline")
            mlflow.log_artifact(str(version_ref_predictions_file), artifact_path="reference_baseline")
            mlflow.log_artifact(str(version_metadata_file), artifact_path="reference_baseline")

            prep_cfg = (
                ((cfg.get("database") or {}).get("profiles") or {})
                .get(profile_name, {})
                .get("preprocessing")
                or {}
            )
            fi_payload = _build_rf_feature_importance(
                pipeline,
                numeric_features=list(prep_cfg.get("numeric_features") or []),
                categorical_features=list(prep_cfg.get("categorical_features") or []),
            )
            if fi_payload is not None:
                with tempfile.TemporaryDirectory() as fi_tmp:
                    fi_dir = Path(fi_tmp) / "feature_importance"
                    fi_dir.mkdir(parents=True, exist_ok=True)
                    (fi_dir / "feature_importance.json").write_text(
                        json.dumps(fi_payload, indent=2),
                        encoding="utf-8",
                    )
                    mlflow.log_artifacts(str(fi_dir), artifact_path="feature_importance")

            run_id = str(run.info.run_id)
            mv = mlflow.register_model(model_uri=model_info.model_uri, name=reg_name)
            new_version = str(mv.version)

            comparison_payload = {
                "profile": profile_name,
                "registered_model_name": reg_name,
                "gate_metric": gate_metric,
                "min_gate_score": min_gate_score,
                "champion_regression_tolerance": tolerance,
                "challenger": {
                    "version": f"v{new_version}",
                    "run_ts": safe_ts,
                    "mlflow_run_id": run_id,
                    "metrics": metrics,
                    "pickle_path": str(version_model_file),
                },
                "previous_champion": {
                    "version": f"v{prior_champion_version}" if prior_champion_version else None,
                    "metrics": champion_metrics,
                },
                "passed_gate": passed_gate,
                "beats_or_matches_champion": beats_or_matches_champion,
                "promoted": promoted,
                "promotion_decision": decision,
                "active_champion_version": (
                    f"v{new_version}"
                    if promoted
                    else (f"v{prior_champion_version}" if prior_champion_version else None)
                ),
            }

            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                comp_json = tmp_dir / "champion_vs_challenger_comparison.json"
                comp_json.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(comp_json), artifact_path="champion_challenger")

                comp_csv = tmp_dir / "champion_vs_challenger_comparison.csv"
                with comp_csv.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(
                        ["role", "model_version", "accuracy", "f1_score", "roc_auc", "status"]
                    )
                    if champion_metrics:
                        writer.writerow(
                            [
                                "previous_champion",
                                f"v{prior_champion_version}" if prior_champion_version else "local_pkl",
                                champion_metrics["accuracy"],
                                champion_metrics["f1_score"],
                                champion_metrics["roc_auc"],
                                "retired" if promoted else "retained_champion",
                            ]
                        )
                    writer.writerow(
                        [
                            "challenger",
                            f"v{new_version}",
                            metrics["accuracy"],
                            metrics["f1_score"],
                            metrics["roc_auc"],
                            decision.lower(),
                        ]
                    )
                mlflow.log_artifact(str(comp_csv), artifact_path="champion_challenger")

            # Update Model Registry tags and aliases (@challenger, @champion, @previous_champion).
            client.set_model_version_tag(reg_name, new_version, "run_ts", safe_ts)
            client.set_model_version_tag(reg_name, new_version, "db_profile", profile_name)
            client.set_model_version_tag(reg_name, new_version, "accuracy", str(metrics["accuracy"]))
            client.set_model_version_tag(reg_name, new_version, "f1_score", str(metrics["f1_score"]))
            client.set_model_version_tag(reg_name, new_version, "roc_auc", str(metrics["roc_auc"]))
            client.set_model_version_tag(reg_name, new_version, "promoted", str(promoted).lower())
            client.set_model_version_tag(
                reg_name, new_version, "local_pickle_path", str(version_model_file)
            )
            client.set_model_version_tag(
                reg_name,
                new_version,
                "lifecycle_role",
                "champion" if promoted else "challenger_rejected",
            )

            client.set_registered_model_alias(reg_name, "challenger", new_version)
            if promoted:
                if prior_champion_version and prior_champion_version != new_version:
                    client.set_registered_model_alias(
                        reg_name, "previous_champion", prior_champion_version
                    )
                    client.set_model_version_tag(
                        reg_name, prior_champion_version, "lifecycle_role", "retired_champion"
                    )
                client.set_registered_model_alias(reg_name, "champion", new_version)

            active_champ_ver = (
                f"v{new_version}"
                if promoted
                else (f"v{prior_champion_version}" if prior_champion_version else "none")
            )
            client.set_tag(run_id, "challenger_model_version", f"v{new_version}")
            client.set_tag(run_id, "active_champion_version", active_champ_ver)
            client.set_tag(run_id, "mlflow_model_uri", f"models:/{reg_name}/{new_version}")

    update_parent_run_summary(
        cfg,
        profile_name,
        parent_run_ts,
        metrics={
            "latest_challenger_accuracy": float(metrics["accuracy"]),
            "latest_challenger_f1_score": float(metrics["f1_score"]),
            "latest_challenger_roc_auc": float(metrics["roc_auc"]),
        },
        tags={
            "registered_model_name": reg_name,
            "active_champion_version": active_champ_ver,
            "latest_challenger_version": f"v{new_version}",
            "promotion_decision": decision,
        },
    )

    return {
        "mlflow_experiment_id": exp_id,
        "mlflow_parent_run_id": parent_run_id,
        "mlflow_run_id": run_id,
        "registered_model_name": reg_name,
        "mlflow_model_version": f"v{new_version}",
        "champion_model_version": active_champ_ver,
        "previous_champion_version": (
            f"v{prior_champion_version}" if prior_champion_version else None
        ),
        "mlflow_model_uri": f"models:/{reg_name}/{new_version}",
        "promotion_decision": decision,
    }


def load_champion_model(
    cfg: dict[str, Any],
    profile_name: str,
    local_model_file: Path,
) -> tuple[Any, dict[str, Any]]:
    """Load the active @champion model from MLflow Model Registry, with local .pkl fallback."""
    mlflow_cfg = get_mlflow_config(cfg, profile_name)
    reg_name = mlflow_cfg.registered_model_name
    champion_uri = f"models:/{reg_name}@champion"

    if is_mlflow_available(mlflow_cfg):
        try:
            _, mlflow_sklearn, _, client = _get_mlflow_modules(mlflow_cfg)
            with _mlflow_uri_scope(mlflow_cfg.tracking_uri):
                mv = client.get_model_version_by_alias(reg_name, "champion")
                model = mlflow_sklearn.load_model(champion_uri)
            return model, {
                "model_source": "mlflow_registry",
                "mlflow_model_name": reg_name,
                "mlflow_model_version": f"v{mv.version}",
                "mlflow_run_id": str(mv.run_id),
                "model_uri": champion_uri,
                "artifact_source": str(mv.source),
                "local_pickle_path": str(local_model_file),
            }
        except Exception as exc:
            if mlflow_cfg.strict and not local_model_file.exists():
                raise RuntimeError(
                    f"Failed to load MLflow champion '{champion_uri}': {exc}"
                ) from exc
            print(
                f"[mlflow] NOTE: Could not load '{champion_uri}' from registry ({exc}); "
                f"falling back to local pickle {local_model_file}."
            )

    if not local_model_file.exists():
        raise FileNotFoundError(
            f"No promoted champion model found in MLflow or at {local_model_file}. Run training first."
        )
    with local_model_file.open("rb") as fh:
        model = pickle.load(fh)
    return model, {
        "model_source": "local_pickle_fallback",
        "mlflow_model_name": reg_name,
        "mlflow_model_version": None,
        "mlflow_run_id": None,
        "model_uri": str(local_model_file),
        "artifact_source": str(local_model_file),
        "local_pickle_path": str(local_model_file),
    }


def log_inference_run(
    cfg: dict[str, Any],
    profile_name: str,
    run_ts: str,
    parent_run_ts: str,
    summary: dict[str, Any],
) -> dict[str, Any] | None:
    """Log Stage 3 batch scoring metadata and version lineage to MLflow."""
    mlflow_cfg = get_mlflow_config(cfg, profile_name)
    resolved = get_or_create_pipeline_parent_run(
        mlflow_cfg, run_ts=parent_run_ts, profile_name=profile_name
    )
    if not resolved:
        return None
    exp_id, parent_run_id = resolved
    mlflow, _, _, _ = _get_mlflow_modules(mlflow_cfg)
    safe_ts = sanitize_run_id(run_ts)
    pred_counts = summary.get("pred_counts") or {}

    with _mlflow_uri_scope(mlflow_cfg.tracking_uri):
        with mlflow.start_run(
            experiment_id=exp_id,
            run_name=f"03_inference__{safe_ts}",
            tags={
                "mlflow.parentRunId": parent_run_id,
                "pipeline_stage": "03_inference",
                "pipeline_run_ts": sanitize_run_id(parent_run_ts),
                "inference_run_ts": safe_ts,
                "db_profile": profile_name,
                "model_version_used": str(summary.get("model_version", "")),
                "mlflow_model_version": str(summary.get("mlflow_model_version") or "local_pkl"),
                "model_source": str(summary.get("model_source", "")),
                "model_uri": str(summary.get("model_uri", "")),
                "prediction_source": str(summary.get("prediction_source", "")),
                "prediction_target_table": str(summary.get("prediction_target_table", "")),
            },
        ) as run:
            mlflow.log_params(
                {
                    "profile": profile_name,
                    "model_version_used": str(summary.get("model_version", "")),
                    "mlflow_model_version": str(summary.get("mlflow_model_version") or "local_pkl"),
                    "model_source": str(summary.get("model_source", "")),
                    "model_uri": str(summary.get("model_uri", "")),
                    "prediction_source": str(summary.get("prediction_source", "")),
                    "prediction_target_table": str(summary.get("prediction_target_table", "")),
                }
            )
            mlflow.log_metrics(
                {
                    "inference_rows": float(summary.get("rows", 0)),
                    "mean_termination_probability": float(summary.get("mean_prob", 0.0)),
                    "active_high_risk_count": float(summary.get("active_high_risk_count", 0)),
                    "predicted_negative_count": float(pred_counts.get("0", 0)),
                    "predicted_positive_count": float(pred_counts.get("1", 0)),
                }
            )
            with tempfile.TemporaryDirectory() as pred_tmp:
                pred_dir = Path(pred_tmp) / "predictions"
                pred_dir.mkdir(parents=True, exist_ok=True)
                (pred_dir / "inference_summary.json").write_text(
                    json.dumps(summary, indent=2, default=str),
                    encoding="utf-8",
                )
                staged_file = Path(str(summary.get("staged_predictions_file") or ""))
                if staged_file.is_file():
                    shutil.copy2(staged_file, pred_dir / "staged_predictions.parquet")
                mlflow.log_artifacts(str(pred_dir), artifact_path="predictions")
            run_id = str(run.info.run_id)

    return {"mlflow_run_id": run_id, "mlflow_parent_run_id": parent_run_id}


def log_drift_run(
    cfg: dict[str, Any],
    profile_name: str,
    run_ts: str,
    parent_run_ts: str,
    drift_report: dict[str, Any],
    champion_model_version: str | None = None,
) -> dict[str, Any] | None:
    """Log aggregate + per-feature statistical drift metrics and drift logs to MLflow."""
    mlflow_cfg = get_mlflow_config(cfg, profile_name)
    resolved = get_or_create_pipeline_parent_run(
        mlflow_cfg, run_ts=parent_run_ts, profile_name=profile_name
    )
    if not resolved:
        return None
    exp_id, parent_run_id = resolved
    mlflow, _, _, _ = _get_mlflow_modules(mlflow_cfg)
    safe_ts = sanitize_run_id(run_ts)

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
            len(drift_report.get("drifted_features") or [])
            + len(drift_report.get("drifted_categories") or [])
        ),
        "drift/drift_detected_flag": 1.0 if drift_report.get("drift_detected") else 0.0,
        "drift/prediction_drift_flag": (
            1.0 if drift_report.get("prediction_drift_detected") else 0.0
        ),
    }
    for key in (
        "reference_mean_prob",
        "current_mean_prob",
        "reference_pos_rate",
        "current_pos_rate",
    ):
        if key in pred_drift:
            drift_metrics[f"drift/{key}"] = float(pred_drift[key])

    for col, stats_dict in num_details.items():
        prefix = f"drift/feature/{_sanitize_metric_name(col)}"
        for mkey in ("ks_stat", "p_value", "psi", "reference_mean", "current_mean"):
            if mkey in stats_dict:
                drift_metrics[_sanitize_metric_name(f"{prefix}/{mkey}")] = float(stats_dict[mkey])

    for col, stats_dict in cat_details.items():
        prefix = f"drift/feature/{_sanitize_metric_name(col)}"
        for mkey in ("js_distance", "chi2_p_value", "psi", "unseen_share"):
            if mkey in stats_dict:
                drift_metrics[_sanitize_metric_name(f"{prefix}/{mkey}")] = float(stats_dict[mkey])

    with _mlflow_uri_scope(mlflow_cfg.tracking_uri):
        with mlflow.start_run(
            experiment_id=exp_id,
            run_name=f"04_drift_monitoring__{safe_ts}",
            tags={
                "mlflow.parentRunId": parent_run_id,
                "pipeline_stage": "04_drift_monitoring",
                "pipeline_run_ts": sanitize_run_id(parent_run_ts),
                "monitor_run_ts": safe_ts,
                "db_profile": profile_name,
                "drift_detected": str(bool(drift_report.get("drift_detected"))).lower(),
                "prediction_drift_detected": str(
                    bool(drift_report.get("prediction_drift_detected"))
                ).lower(),
                "drifted_features": json.dumps(drift_report.get("drifted_features") or []),
                "drifted_categories": json.dumps(drift_report.get("drifted_categories") or []),
                "prediction_source": str(drift_report.get("prediction_source", "")),
                "prediction_target_table": str(drift_report.get("prediction_target_table", "")),
                "champion_model_version": str(champion_model_version or "unknown"),
            },
        ) as run:
            mlflow.log_params(
                {
                    "profile": profile_name,
                    "prediction_source": str(drift_report.get("prediction_source", "")),
                    "prediction_target_table": str(drift_report.get("prediction_target_table", "")),
                    "ks_stat_threshold": float(drift_report.get("ks_stat_threshold", 0.15)),
                    "psi_threshold": float(drift_report.get("psi_threshold", 0.25)),
                    "js_distance_threshold": float(drift_report.get("js_distance_threshold", 0.15)),
                }
            )
            mlflow.log_metrics(drift_metrics)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                report_json = tmp_dir / "drift_status.json"
                report_json.write_text(json.dumps(drift_report, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(report_json), artifact_path="drift_logs")

                num_csv = tmp_dir / "numeric_feature_drift.csv"
                with num_csv.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(
                        [
                            "feature",
                            "ks_stat",
                            "p_value",
                            "psi",
                            "reference_mean",
                            "current_mean",
                            "drifted",
                        ]
                    )
                    for col, d in num_details.items():
                        writer.writerow(
                            [
                                col,
                                d.get("ks_stat"),
                                d.get("p_value"),
                                d.get("psi"),
                                d.get("reference_mean"),
                                d.get("current_mean"),
                                d.get("drifted"),
                            ]
                        )
                mlflow.log_artifact(str(num_csv), artifact_path="drift_logs")

                cat_csv = tmp_dir / "categorical_feature_drift.csv"
                with cat_csv.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(
                        [
                            "feature",
                            "js_distance",
                            "chi2_stat",
                            "chi2_p_value",
                            "psi",
                            "unseen_share",
                            "drifted",
                        ]
                    )
                    for col, d in cat_details.items():
                        writer.writerow(
                            [
                                col,
                                d.get("js_distance"),
                                d.get("chi2_stat"),
                                d.get("chi2_p_value"),
                                d.get("psi"),
                                d.get("unseen_share"),
                                d.get("drifted"),
                            ]
                        )
                mlflow.log_artifact(str(cat_csv), artifact_path="drift_logs")

                summary_txt = tmp_dir / "drift_summary.txt"
                summary_txt.write_text(
                    "\n".join(
                        [
                            f"Profile: {profile_name}",
                            f"Run TS: {safe_ts}",
                            f"Checked At: {drift_report.get('checked_at')}",
                            f"Prediction Source: {drift_report.get('prediction_source')}",
                            f"Target Table: {drift_report.get('prediction_target_table')}",
                            f"Champion Model Version: {champion_model_version or 'unknown'}",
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
                mlflow.log_artifact(str(summary_txt), artifact_path="drift_logs")

            run_id = str(run.info.run_id)

    update_parent_run_summary(
        cfg,
        profile_name,
        parent_run_ts,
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
            "active_champion_version": str(champion_model_version or "unknown"),
        },
        terminate=True,
    )

    return {"mlflow_run_id": run_id, "mlflow_parent_run_id": parent_run_id}
