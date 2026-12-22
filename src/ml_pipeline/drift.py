"""Stage 4: Idempotent prediction release and multi-modal statistical drift detection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sqlalchemy import and_, delete

from ml_pipeline.config import (
    get_model_paths,
    get_run_paths,
    load_config,
    read_run_pointer,
    resolve_effective_run_ts,
    resolve_path,
)
from ml_pipeline.db import (
    build_sa_table,
    ensure_output_tables,
    get_engine,
    publish_predictions_in_place,
)
from ml_pipeline.mlflow_tracking import log_drift_run


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Calculate Population Stability Index (PSI) across reference quantile bins or discrete values."""
    ref_vals = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur_vals = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    unique_ref = np.unique(ref_vals)
    if len(unique_ref) <= n_bins:
        # Discrete / low-cardinality numeric feature (e.g. Likert satisfaction ratings 1..4)
        categories = sorted(set(unique_ref.tolist()) | set(np.unique(cur_vals).tolist()))
        ref_counts = np.array([(ref_vals == c).sum() for c in categories], dtype=float)
        cur_counts = np.array([(cur_vals == c).sum() for c in categories], dtype=float)
    else:
        raw_edges = np.percentile(ref_vals, np.linspace(0, 100, n_bins + 1))
        edges = np.unique(raw_edges)
        if len(edges) < 2:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        # Merge adjacent edges when a bin receives zero reference observations due to ties.
        ref_counts, _ = np.histogram(ref_vals, bins=edges)
        if (ref_counts == 0).any() and len(edges) > 2:
            merged_edges = [edges[0]]
            for idx in range(1, len(edges) - 1):
                if ref_counts[idx - 1] > 0:
                    merged_edges.append(edges[idx])
            merged_edges.append(edges[-1])
            edges = np.array(merged_edges, dtype=float)
            ref_counts, _ = np.histogram(ref_vals, bins=edges)
        cur_counts, _ = np.histogram(cur_vals, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref_vals), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur_vals), 1), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_numeric_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: list[str],
    ks_threshold: float,
    p_threshold: float,
    psi_threshold: float,
) -> tuple[dict[str, Any], list[str]]:
    """Detect numeric feature drift via 2-sample KS test (effect + significance) and PSI."""
    details: dict[str, Any] = {}
    drifted: list[str] = []

    for col in numeric_features:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna()
        ks_res = stats.ks_2samp(ref_vals, cur_vals)
        ks_stat = float(ks_res.statistic)
        p_value = float(ks_res.pvalue)
        psi_val = calculate_psi(ref_vals, cur_vals)

        ks_drifted = bool(ks_stat > ks_threshold and p_value < p_threshold)
        psi_drifted = bool(psi_val > psi_threshold)
        is_drifted = bool(ks_drifted or psi_drifted)
        if is_drifted:
            drifted.append(col)

        details[col] = {
            "ks_stat": round(ks_stat, 6),
            "p_value": round(p_value, 6),
            "psi": round(psi_val, 6),
            "drifted": is_drifted,
            "ks_drifted": ks_drifted,
            "psi_drifted": psi_drifted,
            "reference_mean": round(float(ref_vals.mean()), 4),
            "current_mean": round(float(cur_vals.mean()), 4),
        }

    return details, drifted


def evaluate_categorical_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    categorical_features: list[str],
    js_threshold: float,
    p_threshold: float,
    psi_threshold: float,
    unseen_threshold: float,
    eps: float = 1e-6,
) -> tuple[dict[str, Any], list[str]]:
    """Detect categorical drift using Jensen-Shannon distance, Chi-Square, PSI, and unseen share."""
    details: dict[str, Any] = {}
    drifted: list[str] = []

    for col in categorical_features:
        ref_s = reference_df[col].astype(str).fillna("Unknown")
        cur_s = current_df[col].astype(str).fillna("Unknown")
        if len(ref_s) == 0 or len(cur_s) == 0:
            continue

        ref_counts = ref_s.value_counts()
        cur_counts = cur_s.value_counts()
        unseen_share = float((~cur_s.isin(ref_counts.index)).mean())

        all_cats = sorted(set(ref_counts.index) | set(cur_counts.index))
        p_ref = np.array([ref_counts.get(c, 0) / len(ref_s) for c in all_cats], dtype=float)
        p_cur = np.array([cur_counts.get(c, 0) / len(cur_s) for c in all_cats], dtype=float)

        js_dist = float(np.nan_to_num(jensenshannon(p_ref, p_cur, base=2.0), nan=0.0))

        p_ref_s = np.clip(p_ref, eps, None)
        p_cur_s = np.clip(p_cur, eps, None)
        p_ref_s = p_ref_s / p_ref_s.sum()
        p_cur_s = p_cur_s / p_cur_s.sum()
        cat_psi = float(np.sum((p_cur_s - p_ref_s) * np.log(p_cur_s / p_ref_s)))

        # Group rare categories (expected count < 5) for valid Chi-Square goodness-of-fit.
        exp_all = p_ref * len(cur_s)
        major_mask = exp_all >= 5.0
        obs_vec: list[float] = []
        exp_vec: list[float] = []
        other_obs = 0.0
        other_exp = 0.0
        for idx, is_major in enumerate(major_mask):
            obs_i = float(cur_counts.get(all_cats[idx], 0))
            exp_i = float(exp_all[idx])
            if is_major:
                obs_vec.append(obs_i)
                exp_vec.append(exp_i)
            else:
                other_obs += obs_i
                other_exp += exp_i
        if other_exp > 0:
            obs_vec.append(other_obs)
            exp_vec.append(other_exp)

        chi2_stat = 0.0
        chi2_p = 1.0
        if len(obs_vec) >= 2 and sum(exp_vec) > 0:
            exp_arr = np.array(exp_vec, dtype=float)
            obs_arr = np.array(obs_vec, dtype=float)
            exp_arr = exp_arr * (obs_arr.sum() / exp_arr.sum())
            chi_res = stats.chisquare(f_obs=obs_arr, f_exp=exp_arr)
            chi2_stat = float(chi_res.statistic)
            chi2_p = float(chi_res.pvalue)

        is_drifted = bool(
            (js_dist > js_threshold and chi2_p < p_threshold)
            or (cat_psi > psi_threshold)
            or (unseen_share > unseen_threshold)
        )
        if is_drifted:
            drifted.append(col)

        details[col] = {
            "js_distance": round(js_dist, 6),
            "chi2_stat": round(chi2_stat, 4),
            "chi2_p_value": round(chi2_p, 6),
            "psi": round(cat_psi, 6),
            "unseen_share": round(unseen_share, 6),
            "drifted": is_drifted,
        }

    return details, drifted


def evaluate_prediction_drift(
    ref_probs: pd.Series,
    cur_probs: pd.Series,
    ks_threshold: float,
    p_threshold: float,
    psi_threshold: float,
) -> dict[str, Any]:
    """Detect model output drift between training baseline probabilities and current batch predictions."""
    ref_arr = pd.to_numeric(ref_probs, errors="coerce").dropna()
    cur_arr = pd.to_numeric(cur_probs, errors="coerce").dropna()
    if len(ref_arr) == 0 or len(cur_arr) == 0:
        return {"ks_stat": 0.0, "p_value": 1.0, "psi": 0.0, "drifted": False}

    ks_res = stats.ks_2samp(ref_arr, cur_arr)
    ks_stat = float(ks_res.statistic)
    p_value = float(ks_res.pvalue)
    psi_val = calculate_psi(ref_arr, cur_arr)
    drifted = bool((ks_stat > ks_threshold and p_value < p_threshold) or (psi_val > psi_threshold))

    return {
        "ks_stat": round(ks_stat, 6),
        "p_value": round(p_value, 6),
        "psi": round(psi_val, 6),
        "reference_mean_prob": round(float(ref_arr.mean()), 4),
        "current_mean_prob": round(float(cur_arr.mean()), 4),
        "reference_pos_rate": round(float((ref_arr >= 0.5).mean()), 4),
        "current_pos_rate": round(float((cur_arr >= 0.5).mean()), 4),
        "drifted": drifted,
    }


def _publish_predictions_idempotently(
    engine: Any,
    schema: str | None,
    predictions_table: str,
    staged_df: pd.DataFrame,
    profile_name: str,
    run_ts: str,
) -> None:
    """Publish batch predictions without DROP TABLE, ensuring idempotency across retries."""
    sa_pred = build_sa_table(predictions_table, schema=schema)
    with engine.begin() as conn:
        from sqlalchemy import column

        stmt = delete(sa_pred).where(
            and_(
                column("db_profile") == profile_name,
                column("inference_run_ts") == run_ts,
            )
        )
        conn.execute(stmt)

    staged_df.to_sql(
        name=predictions_table,
        con=engine,
        schema=schema,
        if_exists="append",
        index=False,
        chunksize=5000,
    )


def release_and_monitor(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    run_ts: str = "manual",
    drift_report_path: str | Path | None = None,
    db_profile: str | None = None,
    features_run_ts: str | None = None,
) -> dict[str, Any]:
    """Release staged predictions to DB and evaluate numeric, categorical, and prediction drift."""
    cfg, profile_name, profile_cfg = load_config(config_path, db_profile=db_profile)
    prep_cfg = profile_cfg["preprocessing"]
    drift_cfg = profile_cfg["drift"]
    tables_cfg = profile_cfg["tables"]

    effective_ts = resolve_effective_run_ts(
        cfg, profile_name, (features_run_ts or "").strip() or run_ts
    )
    feature_paths = get_run_paths(cfg, profile_name, effective_ts)
    stage_paths = get_run_paths(cfg, profile_name, run_ts)
    model_paths = get_model_paths(cfg, profile_name)

    staged_df = pd.read_parquet(stage_paths.staged_predictions_file)
    current_df = pd.read_parquet(feature_paths.inference_features_file)
    reference_df = pd.read_parquet(model_paths.champion_ref_features_file)

    pointer = read_run_pointer(cfg, profile_name, effective_ts)
    if "prediction_source" in staged_df.columns and len(staged_df) > 0:
        prediction_source = str(staged_df["prediction_source"].iloc[0])
    else:
        prediction_source = str(pointer.get("prediction_source") or "split_80_20")

    predictions_table = tables_cfg["predictions_table"]
    prediction_target_table = str(pointer.get("prediction_target_table") or predictions_table)
    if prediction_source == "split_80_20":
        prediction_target_table = predictions_table
    champion_model_version = (
        str(staged_df["model_version"].iloc[0])
        if "model_version" in staged_df.columns and len(staged_df) > 0
        else "unknown"
    )
    inference_rows = int(len(staged_df))

    numeric_features = list(prep_cfg.get("numeric_features") or [])
    categorical_features = list(prep_cfg.get("categorical_features") or [])

    ks_threshold = float(drift_cfg.get("ks_stat_threshold", 0.15))
    p_threshold = float(drift_cfg.get("p_value_threshold", 0.05))
    psi_threshold = float(drift_cfg.get("psi_threshold", 0.25))
    js_threshold = float(drift_cfg.get("js_distance_threshold", 0.15))
    unseen_threshold = float(drift_cfg.get("unseen_category_threshold", 0.05))
    pred_ks_threshold = float(drift_cfg.get("prediction_ks_threshold", ks_threshold))
    min_drifted = int(drift_cfg.get("min_drifted_features_to_retrain", 1))

    numeric_details, drifted_numeric = evaluate_numeric_drift(
        reference_df, current_df, numeric_features, ks_threshold, p_threshold, psi_threshold
    )
    categorical_details, drifted_categories = evaluate_categorical_drift(
        reference_df,
        current_df,
        categorical_features,
        js_threshold,
        p_threshold,
        psi_threshold,
        unseen_threshold,
    )

    if model_paths.champion_ref_predictions_file.exists():
        ref_preds_df = pd.read_parquet(model_paths.champion_ref_predictions_file)
        prediction_drift = evaluate_prediction_drift(
            ref_preds_df["termination_probability"],
            staged_df["termination_probability"],
            pred_ks_threshold,
            p_threshold,
            psi_threshold,
        )
    else:
        prediction_drift = {"ks_stat": 0.0, "p_value": 1.0, "psi": 0.0, "drifted": False}

    max_ks_stat = max(
        [d["ks_stat"] for d in numeric_details.values()] or [0.0]
    )
    max_psi = max(
        [d["psi"] for d in numeric_details.values()]
        + [d["psi"] for d in categorical_details.values()]
        + [float(prediction_drift.get("psi", 0.0))]
    )
    max_js_distance = max(
        [d["js_distance"] for d in categorical_details.values()] or [0.0]
    )

    total_drifted_features = len(drifted_numeric) + len(drifted_categories)
    prediction_drift_detected = bool(prediction_drift.get("drifted", False))
    drift_detected = bool(total_drifted_features >= min_drifted or prediction_drift_detected)
    checked_at = datetime.now(timezone.utc).isoformat()

    all_details = {
        "numeric": numeric_details,
        "categorical": categorical_details,
        "prediction": prediction_drift,
    }

    engine, target_label = get_engine(profile_cfg)
    try:
        schema = None if engine.dialect.name == "sqlite" else profile_cfg.get("schema")
        ensure_output_tables(engine, profile_cfg)

        monitoring_table = tables_cfg["monitoring_table"]

        if prediction_source == "inference_table":
            publish_predictions_in_place(
                engine=engine,
                schema=schema,
                target_table=prediction_target_table,
                id_col=prep_cfg["id_column"],
                staged_df=staged_df,
            )
        elif prediction_source == "null_target":
            publish_predictions_in_place(
                engine=engine,
                schema=schema,
                target_table=prediction_target_table,
                id_col=prep_cfg["id_column"],
                staged_df=staged_df,
                target_col=prep_cfg.get("target_column"),
                only_missing_target=True,
            )
        else:
            _publish_predictions_idempotently(
                engine,
                schema,
                predictions_table,
                staged_df,
                profile_name,
                stage_paths.run_ts,
            )

        log_row = pd.DataFrame(
            [
                {
                    "run_ts": stage_paths.run_ts,
                    "db_profile": profile_name,
                    "checked_at": checked_at,
                    "prediction_source": prediction_source,
                    "inference_rows": inference_rows,
                    "max_ks_stat": round(float(max_ks_stat), 6),
                    "max_psi": round(float(max_psi), 6),
                    "max_js_distance": round(float(max_js_distance), 6),
                    "prediction_ks_stat": float(prediction_drift.get("ks_stat", 0.0)),
                    "ks_threshold": ks_threshold,
                    "psi_threshold": psi_threshold,
                    "drift_detected": drift_detected,
                    "drifted_features": json.dumps(drifted_numeric),
                    "drifted_categories": json.dumps(drifted_categories),
                    "prediction_drift_detected": prediction_drift_detected,
                    "details_json": json.dumps(all_details),
                }
            ]
        )
        log_row.to_sql(
            name=monitoring_table,
            con=engine,
            schema=schema,
            if_exists="append",
            index=False,
        )
    finally:
        engine.dispose()

    drift_report: dict[str, Any] = {
        "profile": profile_name,
        "db_target": target_label,
        "run_ts": stage_paths.run_ts,
        "checked_at": checked_at,
        "prediction_source": prediction_source,
        "prediction_target_table": prediction_target_table,
        "champion_model_version": champion_model_version,
        "inference_rows": inference_rows,
        "max_ks_stat": round(float(max_ks_stat), 6),
        "max_psi": round(float(max_psi), 6),
        "max_js_distance": round(float(max_js_distance), 6),
        "prediction_ks_stat": float(prediction_drift.get("ks_stat", 0.0)),
        "ks_stat_threshold": ks_threshold,
        "p_value_threshold": p_threshold,
        "psi_threshold": psi_threshold,
        "js_distance_threshold": js_threshold,
        "drift_detected": drift_detected,
        "drifted_features": drifted_numeric,
        "drifted_categories": drifted_categories,
        "prediction_drift_detected": prediction_drift_detected,
        "feature_details": numeric_details,
        "categorical_details": categorical_details,
        "prediction_drift": prediction_drift,
    }

    mlflow_drift = log_drift_run(
        cfg=cfg,
        profile_name=profile_name,
        run_ts=stage_paths.run_ts,
        parent_run_ts=effective_ts,
        drift_report=drift_report,
        champion_model_version=champion_model_version,
    )
    if mlflow_drift:
        drift_report.update(mlflow_drift)

    report_file = (
        resolve_path(drift_report_path) if drift_report_path else stage_paths.drift_report_file
    )
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(drift_report, indent=2), encoding="utf-8")

    print(
        f"[04_release_and_monitor] profile={profile_name} | source={prediction_source} | "
        f"target_table={prediction_target_table} | published={len(staged_df)} | "
        f"drift_detected={drift_detected} | max_ks={max_ks_stat:.4f} | "
        f"max_psi={max_psi:.4f} | max_js={max_js_distance:.4f} | "
        f"pred_drift={prediction_drift_detected}"
    )
    return drift_report
