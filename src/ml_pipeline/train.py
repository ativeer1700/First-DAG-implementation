"""Stage 2: Model training, quality gate, challenger-vs-champion check, and versioned promotion."""

from __future__ import annotations

import json
import pickle
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_pipeline.config import (
    get_model_paths,
    get_run_paths,
    load_config,
    resolve_effective_run_ts,
    resolve_path,
)
from ml_pipeline.mlflow_tracking import load_champion_model, log_and_register_training_run


def _compute_metrics(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }


def _evaluate_existing_champion(
    cfg: dict[str, Any],
    profile_name: str,
    champion_model_file: Path,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
    try:
        champion_model, champion_info = load_champion_model(cfg, profile_name, champion_model_file)
        return _compute_metrics(champion_model, X_test, y_test), champion_info
    except FileNotFoundError:
        return None, None
    except Exception as exc:
        print(f"WARNING: Could not evaluate existing champion ({exc}); skipping comparison.")
        return None, None


def _promote_version_to_champion(
    src_files: list[Path],
    champion_dir: Path,
) -> None:
    champion_dir.mkdir(parents=True, exist_ok=True)
    for src in src_files:
        tmp_dst = champion_dir / f".tmp_{src.name}"
        final_dst = champion_dir / src.name
        shutil.copy2(src, tmp_dst)
        tmp_dst.replace(final_dst)


def run_training_and_gate(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    run_ts: str = "manual",
    gate_report_path: str | Path | None = None,
    db_profile: str | None = None,
    features_run_ts: str | None = None,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Train a RandomForest pipeline, enforce quality + challenger-champion gates, and save artifacts."""
    cfg, profile_name, profile_cfg = load_config(config_path, db_profile=db_profile)
    prep_cfg = profile_cfg["preprocessing"]
    model_cfg = profile_cfg["model"]

    effective_ts = resolve_effective_run_ts(
        cfg, profile_name, (features_run_ts or "").strip() or run_ts
    )
    run_paths = get_run_paths(cfg, profile_name, effective_ts)
    model_paths = get_model_paths(cfg, profile_name, run_ts=run_ts)

    if not run_paths.train_features_file.exists():
        raise FileNotFoundError(
            f"Historical training features file not found at {run_paths.train_features_file}. "
            "Ensure raw_table contains labeled historical rows and run Stage 1 first."
        )

    df = pd.read_parquet(run_paths.train_features_file)
    if df["target"].nunique() < 2:
        raise ValueError(
            "Historical training data must contain at least 2 distinct target classes to train."
        )
    numeric_features = list(prep_cfg.get("numeric_features") or [])
    categorical_features = list(prep_cfg.get("categorical_features") or [])
    feature_cols = numeric_features + categorical_features

    X = df[feature_cols].copy()
    y = df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features))

    pipeline = Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=transformers)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=int(model_cfg.get("n_estimators", 200)),
                    max_depth=int(model_cfg.get("max_depth", 12)),
                    min_samples_leaf=int(model_cfg.get("min_samples_leaf", 1)),
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    metrics = _compute_metrics(pipeline, X_test, y_test)

    gate_metric = str(model_cfg.get("gate_metric", "f1_score"))
    min_gate_score = float(model_cfg.get("min_gate_score", 0.70))
    tolerance = float(model_cfg.get("champion_regression_tolerance", 0.02))

    challenger_score = float(metrics[gate_metric])
    passed_gate = bool(challenger_score >= min_gate_score)

    champion_metrics, prior_champion_info = _evaluate_existing_champion(
        cfg, profile_name, model_paths.champion_model_file, X_test, y_test
    )
    champion_exists = champion_metrics is not None or model_paths.champion_model_file.exists()

    if champion_metrics is None:
        beats_or_matches_champion = True
    else:
        champion_score = float(champion_metrics[gate_metric])
        beats_or_matches_champion = bool(challenger_score >= champion_score - tolerance)

    promoted = bool((passed_gate and beats_or_matches_champion) or force_promote)

    assert model_paths.version_dir is not None
    assert model_paths.version_model_file is not None
    assert model_paths.version_ref_features_file is not None
    assert model_paths.version_ref_predictions_file is not None
    assert model_paths.version_metadata_file is not None

    model_paths.version_dir.mkdir(parents=True, exist_ok=True)
    with model_paths.version_model_file.open("wb") as fh:
        pickle.dump(pipeline, fh, protocol=pickle.HIGHEST_PROTOCOL)
    X_train.to_parquet(model_paths.version_ref_features_file, index=False)

    # Use held-out test probabilities rounded identically to inference so prediction baseline
    # avoids in-sample overconfidence and floating-point rounding drift.
    ref_probs = np.round(np.asarray(pipeline.predict_proba(X_test)[:, 1], dtype=float), 4)
    pd.DataFrame({"termination_probability": ref_probs}).to_parquet(
        model_paths.version_ref_predictions_file, index=False
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "profile": profile_name,
        "run_ts": run_paths.run_ts if effective_ts != run_ts else str(run_ts),
        "model_version": str(run_ts),
        "model_format": "pickle",
        "model_file": str(model_paths.version_model_file),
        "trained_at": trained_at,
        "metrics": metrics,
        "champion_metrics": champion_metrics,
        "prior_champion_source": (prior_champion_info or {}).get("model_source"),
        "prior_champion_mlflow_version": (prior_champion_info or {}).get("mlflow_model_version"),
        "gate_metric": gate_metric,
        "min_gate_score": min_gate_score,
        "champion_regression_tolerance": tolerance,
        "passed_gate": passed_gate,
        "beats_or_matches_champion": beats_or_matches_champion,
        "promoted": promoted,
        "id_column": prep_cfg["id_column"],
        "target_column": prep_cfg["target_column"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    model_paths.version_metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    mlflow_info = log_and_register_training_run(
        cfg=cfg,
        profile_name=profile_name,
        run_ts=str(run_ts),
        parent_run_ts=effective_ts,
        pipeline=pipeline,
        X_train_sample=X_train.head(5),
        y_pred_sample=pipeline.predict(X_train.head(5)),
        metrics=metrics,
        champion_metrics=champion_metrics,
        gate_metric=gate_metric,
        min_gate_score=min_gate_score,
        tolerance=tolerance,
        passed_gate=passed_gate,
        beats_or_matches_champion=beats_or_matches_champion,
        promoted=promoted,
        model_params=model_cfg,
        version_model_file=model_paths.version_model_file,
        version_ref_features_file=model_paths.version_ref_features_file,
        version_ref_predictions_file=model_paths.version_ref_predictions_file,
        version_metadata_file=model_paths.version_metadata_file,
        champion_model_file=model_paths.champion_model_file,
        train_rows=int(len(X_train)),
        test_rows=int(len(X_test)),
    )
    if mlflow_info:
        metadata.update(mlflow_info)
        model_paths.version_metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if promoted:
        metadata["model_file"] = str(model_paths.champion_model_file)
        model_paths.version_metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        _promote_version_to_champion(
            [
                model_paths.version_model_file,
                model_paths.version_ref_features_file,
                model_paths.version_ref_predictions_file,
                model_paths.version_metadata_file,
            ],
            model_paths.champion_dir,
        )
        print(
            f"[02_train_model] profile={profile_name} | PROMOTED version={run_ts} "
            f"(mlflow={metadata.get('mlflow_model_version', 'local')}) | "
            f"{gate_metric}={challenger_score:.4f} | metrics={metrics}"
        )
    else:
        print(
            f"[02_train_model] profile={profile_name} | NOT PROMOTED version={run_ts} | "
            f"passed_gate={passed_gate} | beats_champion={beats_or_matches_champion} | "
            f"challenger={metrics} | champion={champion_metrics}"
        )

    gate_file = (
        resolve_path(gate_report_path) if gate_report_path else run_paths.gate_report_file
    )
    gate_file.parent.mkdir(parents=True, exist_ok=True)
    gate_report = {
        "profile": profile_name,
        "model_version": str(run_ts),
        "model_file": str(
            model_paths.champion_model_file if promoted else model_paths.version_model_file
        ),
        "passed_gate": passed_gate,
        "beats_or_matches_champion": beats_or_matches_champion,
        "promoted": promoted,
        "champion_available": bool(promoted or champion_exists),
        "gate_metric": gate_metric,
        "min_gate_score": min_gate_score,
        "metrics": metrics,
        "champion_metrics": champion_metrics,
        **(mlflow_info or {}),
    }
    gate_file.write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    return gate_report
