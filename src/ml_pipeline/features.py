"""Stage 1: Profile-driven extraction, data quality gates, and feature engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import column, select

from ml_pipeline.config import (
    get_run_paths,
    load_config,
    write_latest_run_pointer,
)
from ml_pipeline.db import build_sa_table, get_engine, validate_identifier


def _required_source_columns(prep_cfg: dict[str, Any]) -> list[str]:
    cols: list[str] = [prep_cfg["id_column"], prep_cfg["target_column"]]
    snap_col = prep_cfg.get("snapshot_date_column")
    if snap_col:
        cols.append(snap_col)

    derived = prep_cfg.get("derived_features") or []
    derived_names = {item["name"] for item in derived}
    for item in derived:
        cols.extend([item["left"], item["right"]])

    for col in prep_cfg.get("numeric_features") or []:
        if col not in derived_names:
            cols.append(col)
    for col in prep_cfg.get("categorical_features") or []:
        cols.append(col)

    # Deduplicate while preserving order.
    seen: set[str] = set()
    ordered: list[str] = []
    for c in cols:
        if c not in seen:
            validate_identifier(c, "column")
            seen.add(c)
            ordered.append(c)
    return ordered


def _validate_raw_quality(
    df: pd.DataFrame,
    prep_cfg: dict[str, Any],
    base_numeric: list[str],
    categorical_features: list[str],
) -> None:
    min_rows = int(prep_cfg.get("min_rows", 50))
    if len(df) < min_rows:
        raise ValueError(
            f"Data quality gate failed: extracted {len(df)} rows, minimum required is {min_rows}."
        )

    max_null_ratio = float(prep_cfg.get("max_null_ratio", 0.40))
    for col in [prep_cfg["id_column"], prep_cfg["target_column"], *base_numeric, *categorical_features]:
        if col not in df.columns:
            raise ValueError(f"Data quality gate failed: missing required column '{col}'.")
        null_ratio = float(df[col].isna().mean())
        if null_ratio > max_null_ratio:
            raise ValueError(
                f"Data quality gate failed: column '{col}' null ratio {null_ratio:.2%} "
                f"exceeds max_null_ratio={max_null_ratio:.2%}."
            )


def _apply_derived_features(df: pd.DataFrame, derived_cfg: list[dict[str, Any]]) -> None:
    for item in derived_cfg:
        name = item["name"]
        op = item["op"]
        left = pd.to_numeric(df[item["left"]], errors="coerce")
        right = pd.to_numeric(df[item["right"]], errors="coerce")
        if op == "subtract":
            df[name] = left - right
        elif op == "add":
            df[name] = left + right
        elif op == "ratio":
            df[name] = left / right.replace(0, pd.NA)
        else:
            raise ValueError(f"Unsupported derived feature operation: '{op}'")


def run_feature_engineering(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    run_ts: str = "manual",
    db_profile: str | None = None,
) -> dict[str, Any]:
    """Extract raw data from the active DB, enforce quality checks, engineer features, and stage Parquet."""
    cfg, profile_name, profile_cfg = load_config(config_path, db_profile=db_profile)
    prep_cfg = profile_cfg["preprocessing"]
    run_paths = get_run_paths(cfg, profile_name, run_ts)
    run_paths.run_dir.mkdir(parents=True, exist_ok=True)

    id_col = prep_cfg["id_column"]
    target_col = prep_cfg["target_column"]
    positive_label = str(prep_cfg["positive_label"])
    negative_label = str(prep_cfg["negative_label"])
    snap_col = prep_cfg.get("snapshot_date_column")
    derived_cfg = prep_cfg.get("derived_features") or []
    derived_names = {d["name"] for d in derived_cfg}

    numeric_features: list[str] = list(prep_cfg.get("numeric_features") or [])
    categorical_features: list[str] = list(prep_cfg.get("categorical_features") or [])
    base_numeric = [c for c in numeric_features if c not in derived_names]
    for item in derived_cfg:
        for operand in (item["left"], item["right"]):
            if operand not in base_numeric:
                base_numeric.append(operand)

    engine, target_label = get_engine(profile_cfg)
    try:
        schema = None if engine.dialect.name == "sqlite" else profile_cfg.get("schema")
        raw_table = profile_cfg["tables"]["raw_table"]
        sa_tbl = build_sa_table(raw_table, schema=schema)
        source_cols = _required_source_columns(prep_cfg)
        stmt = select(*(column(c) for c in source_cols)).select_from(sa_tbl)
        with engine.connect() as conn:
            raw_df = pd.read_sql(stmt, conn)
    finally:
        engine.dispose()

    print(
        f"[01_features] profile={profile_name} | db={target_label} | "
        f"raw_shape={raw_df.shape} | run_ts={run_paths.run_ts}"
    )

    if snap_col:
        raw_df["_snapshot_dt"] = pd.to_datetime(raw_df[snap_col], errors="coerce")
        if raw_df["_snapshot_dt"].isna().any():
            raise ValueError(f"Found unparseable '{snap_col}' values in {raw_table}.")
        working_df = (
            raw_df.sort_values([id_col, "_snapshot_dt"])
            .groupby(id_col, as_index=False)
            .last()
            .drop(columns=["_snapshot_dt"], errors="ignore")
        )
    else:
        working_df = raw_df.drop_duplicates(subset=[id_col], keep="last").copy()

    _validate_raw_quality(working_df, prep_cfg, base_numeric, categorical_features)

    # Coerce base numeric inputs and validate post-coercion non-empty medians before derived math.
    for col in base_numeric:
        working_df[col] = pd.to_numeric(working_df[col], errors="coerce")
        median_val = working_df[col].median()
        if pd.isna(median_val):
            raise ValueError(f"Numeric column '{col}' contains no valid numbers after coercion.")
        working_df[col] = working_df[col].fillna(median_val)

    _apply_derived_features(working_df, derived_cfg)

    for col in numeric_features:
        working_df[col] = pd.to_numeric(working_df[col], errors="coerce")
        median_val = working_df[col].median()
        if pd.isna(median_val):
            raise ValueError(f"Feature '{col}' contains no valid numbers after coercion.")
        working_df[col] = working_df[col].fillna(median_val)

    for col in categorical_features:
        working_df[col] = (
            working_df[col]
            .astype("object")
            .where(working_df[col].notna(), "Unknown")
            .astype(str)
        )

    label_map = {positive_label: 1, negative_label: 0}
    target_series = working_df[target_col].astype(str).str.strip()
    working_df["target"] = target_series.map(label_map)
    if working_df["target"].isna().any():
        unmapped = target_series[working_df["target"].isna()].unique().tolist()
        raise ValueError(f"Unexpected target labels encountered in '{target_col}': {unmapped}")
    working_df["target"] = working_df["target"].astype(int)
    working_df["is_active"] = working_df["target"] == 0

    output_cols = [id_col, *numeric_features, *categorical_features, "target", "is_active"]
    final_df = working_df[output_cols].copy()
    final_df.to_parquet(run_paths.features_file, index=False)
    write_latest_run_pointer(cfg, profile_name, run_paths.run_ts)

    class_counts = {str(k): int(v) for k, v in final_df["target"].value_counts().sort_index().items()}
    print(f"Saved clean features to {run_paths.features_file} | shape={final_df.shape} | counts={class_counts}")
    return {
        "profile": profile_name,
        "db_target": target_label,
        "run_ts": run_paths.run_ts,
        "features_file": str(run_paths.features_file),
        "rows": int(len(final_df)),
        "active_rows": int(final_df["is_active"].sum()),
        "class_counts": class_counts,
    }
