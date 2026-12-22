"""Stage 3: Champion model loading, batch inference, and sanity assertions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_pipeline.config import (
    get_model_paths,
    get_run_paths,
    load_config,
    read_run_pointer,
    resolve_effective_run_ts,
)
from ml_pipeline.mlflow_tracking import load_champion_model, log_inference_run


def run_batch_inference(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    run_ts: str = "manual",
    db_profile: str | None = None,
    features_run_ts: str | None = None,
) -> dict[str, Any]:
    """Score latest features with the profile's promoted champion model and stage predictions."""
    cfg, profile_name, profile_cfg = load_config(config_path, db_profile=db_profile)
    prep_cfg = profile_cfg["preprocessing"]

    effective_ts = resolve_effective_run_ts(
        cfg, profile_name, (features_run_ts or "").strip() or run_ts
    )
    run_paths = get_run_paths(cfg, profile_name, effective_ts)
    model_paths = get_model_paths(cfg, profile_name)

    if not run_paths.inference_features_file.exists():
        raise FileNotFoundError(
            f"Inference features file not found at {run_paths.inference_features_file}. "
            "Run feature engineering first."
        )

    model, champion_info = load_champion_model(cfg, profile_name, model_paths.champion_model_file)
    model_metadata = (
        json.loads(model_paths.champion_metadata_file.read_text(encoding="utf-8"))
        if model_paths.champion_metadata_file.exists()
        else {}
    )
    features_df = pd.read_parquet(run_paths.inference_features_file)
    assert "target" not in features_df.columns, "Inference features must not contain 'target' column"

    pointer = read_run_pointer(cfg, profile_name, effective_ts)
    prediction_source = str(pointer.get("prediction_source") or "split_80_20")
    prediction_target_table = str(
        pointer.get("prediction_target_table") or profile_cfg["tables"]["predictions_table"]
    )

    mlflow_ver = champion_info.get("mlflow_model_version")
    base_ver = str(model_metadata.get("model_version") or model_metadata.get("run_ts") or "unknown")
    resolved_model_version = f"{mlflow_ver} ({base_ver})" if mlflow_ver else base_ver

    id_col = prep_cfg["id_column"]
    feature_cols = list(prep_cfg.get("numeric_features") or []) + list(
        prep_cfg.get("categorical_features") or []
    )
    X = features_df[feature_cols].copy()

    preds = np.asarray(model.predict(X))
    probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)

    assert len(preds) == len(features_df), f"Row count mismatch: {len(preds)} vs {len(features_df)}"
    assert len(probs) == len(features_df), f"Prob count mismatch: {len(probs)} vs {len(features_df)}"
    assert not np.isnan(probs).any(), "NaN values found in predicted probabilities"
    assert ((probs >= 0.0) & (probs <= 1.0)).all(), "Probabilities outside [0.0, 1.0] range"
    assert set(np.unique(preds)).issubset({0, 1}), f"Predictions not strictly binary: {np.unique(preds)}"

    # Write staged predictions keyed by the invoking run_ts so retries/redeploys stay isolated.
    output_paths = get_run_paths(cfg, profile_name, run_ts)
    output_paths.run_dir.mkdir(parents=True, exist_ok=True)

    is_active = (
        features_df["is_active"].astype(bool)
        if "is_active" in features_df.columns
        else pd.Series(True, index=features_df.index)
    )
    staged_df = pd.DataFrame(
        {
            "db_profile": profile_name,
            "record_id": features_df[id_col].astype(str).values,
            "is_active": is_active.values,
            "predicted_termination": preds.astype(int),
            "termination_probability": np.round(probs, 4).astype(float),
            "model_version": resolved_model_version,
            "inference_run_ts": output_paths.run_ts,
            "predicted_at": datetime.now(timezone.utc).isoformat(),
            "prediction_source": prediction_source,
        }
    )
    staged_df.to_parquet(output_paths.staged_predictions_file, index=False)

    pred_counts = {str(k): int(v) for k, v in staged_df["predicted_termination"].value_counts().sort_index().items()}
    mean_prob = float(staged_df["termination_probability"].mean())
    active_high_risk = int(
        ((staged_df["is_active"]) & (staged_df["termination_probability"] >= 0.5)).sum()
    )

    summary: dict[str, Any] = {
        "profile": profile_name,
        "run_ts": output_paths.run_ts,
        "features_run_ts": effective_ts,
        "prediction_source": prediction_source,
        "prediction_target_table": prediction_target_table,
        "model_version": resolved_model_version,
        "mlflow_model_version": mlflow_ver,
        "model_source": champion_info.get("model_source"),
        "model_uri": champion_info.get("model_uri"),
        "staged_predictions_file": str(output_paths.staged_predictions_file),
        "rows": int(len(staged_df)),
        "pred_counts": pred_counts,
        "mean_prob": round(mean_prob, 4),
        "active_high_risk_count": active_high_risk,
    }

    mlflow_inf = log_inference_run(
        cfg=cfg,
        profile_name=profile_name,
        run_ts=output_paths.run_ts,
        parent_run_ts=effective_ts,
        summary=summary,
    )
    if mlflow_inf:
        summary.update(mlflow_inf)

    print(
        f"[03_inference] profile={profile_name} | source={prediction_source} | "
        f"target_table={prediction_target_table} | model_version={resolved_model_version} | "
        f"model_source={champion_info.get('model_source')} | "
        f"rows={len(staged_df)} | counts={pred_counts} | mean_prob={mean_prob:.4f}"
    )
    return summary
