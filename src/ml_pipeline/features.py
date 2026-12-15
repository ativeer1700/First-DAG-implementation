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
from ml_pipeline.db import (
    build_sa_table,
    get_engine,
    inspect_source_data_split,
    target_missing_expr,
    target_present_expr,
    validate_identifier,
)


def _required_source_columns(
    prep_cfg: dict[str, Any],
    include_target: bool = True,
    available_cols: set[str] | None = None,
) -> list[str]:
    cols: list[str] = [prep_cfg["id_column"]]
    if include_target:
        cols.append(prep_cfg["target_column"])
    snap_col = prep_cfg.get("snapshot_date_column")
    if snap_col and (available_cols is None or snap_col in available_cols):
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


def _deduplicate_snapshots(
    df: pd.DataFrame,
    id_col: str,
    snap_col: str | None,
    table_name: str,
) -> pd.DataFrame:
    if snap_col and snap_col in df.columns:
        df = df.copy()
        df["_snapshot_dt"] = pd.to_datetime(df[snap_col], errors="coerce")
        if df["_snapshot_dt"].isna().any():
            raise ValueError(f"Found unparseable '{snap_col}' values in {table_name}.")
        return (
            df.sort_values([id_col, "_snapshot_dt"])
            .groupby(id_col, as_index=False)
            .last()
            .drop(columns=["_snapshot_dt"], errors="ignore")
        )
    return df.drop_duplicates(subset=[id_col], keep="last").copy()


def _validate_raw_quality(
    df: pd.DataFrame,
    prep_cfg: dict[str, Any],
    base_numeric: list[str],
    categorical_features: list[str],
    require_target: bool = True,
    require_min_rows: bool = True,
) -> None:
    min_rows = int(prep_cfg.get("min_rows", 50)) if require_min_rows else 1
    if len(df) < min_rows:
        raise ValueError(
            f"Data quality gate failed: extracted {len(df)} rows, minimum required is {min_rows}."
        )

    required_cols = [prep_cfg["id_column"], *base_numeric, *categorical_features]
    if require_target:
        required_cols.insert(1, prep_cfg["target_column"])

    max_null_ratio = float(prep_cfg.get("max_null_ratio", 0.40))
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Data quality gate failed: missing required column '{col}'.")
        null_ratio = float(df[col].isna().mean())
        if null_ratio > max_null_ratio:
            raise ValueError(
                f"Data quality gate failed: column '{col}' null ratio {null_ratio:.2%} "
                f"exceeds max_null_ratio={max_null_ratio:.2%}."
            )


def _clean_feature_columns(
    df: pd.DataFrame,
    base_numeric: list[str],
    derived_cfg: list[dict[str, Any]],
    numeric_features: list[str],
    categorical_features: list[str],
    fallback_medians: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    working = df.copy()
    medians: dict[str, float] = {}

    for col in base_numeric:
        working[col] = pd.to_numeric(working[col], errors="coerce")
        median_val = working[col].median()
        if pd.isna(median_val):
            if fallback_medians and col in fallback_medians:
                median_val = fallback_medians[col]
            else:
                raise ValueError(f"Numeric column '{col}' contains no valid numbers after coercion.")
        medians[col] = float(median_val)
        working[col] = working[col].fillna(median_val)

    _apply_derived_features(working, derived_cfg)

    for col in numeric_features:
        working[col] = pd.to_numeric(working[col], errors="coerce")
        median_val = working[col].median()
        if pd.isna(median_val):
            if fallback_medians and col in fallback_medians:
                median_val = fallback_medians[col]
            else:
                raise ValueError(f"Feature '{col}' contains no valid numbers after coercion.")
        medians[col] = float(median_val)
        working[col] = working[col].fillna(median_val)

    for col in categorical_features:
        working[col] = (
            working[col]
            .astype("object")
            .where(working[col].notna(), "Unknown")
            .astype(str)
        )

    return working, medians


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
    """Extract historical training rows and new prediction rows, validate quality, and stage Parquet."""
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
        from sqlalchemy import inspect as sa_inspect

        split_info = inspect_source_data_split(engine, profile_cfg, target_label=target_label)
        prediction_source = split_info["prediction_source"]
        schema = None if engine.dialect.name == "sqlite" else profile_cfg.get("schema")
        raw_table = split_info["raw_table"]
        sa_raw = build_sa_table(raw_table, schema=schema)

        raw_cols = {c["name"] for c in sa_inspect(engine).get_columns(raw_table, schema=schema)}
        train_source_cols = _required_source_columns(prep_cfg, include_target=True)
        missing_in_raw = [c for c in train_source_cols if c not in raw_cols]
        if missing_in_raw:
            raise ValueError(
                f"Data quality gate failed: missing required columns in '{raw_table}': {missing_in_raw}."
            )

        train_stmt = (
            select(*(column(c) for c in train_source_cols))
            .select_from(sa_raw)
            .where(target_present_expr(target_col))
        )
        with engine.connect() as conn:
            train_raw_df = pd.read_sql(train_stmt, conn)

        inf_raw_df: pd.DataFrame | None = None
        inf_source_name = raw_table
        if prediction_source == "inference_table":
            inf_table = split_info["inference_table"]
            assert inf_table is not None
            inf_source_name = inf_table
            sa_inf = build_sa_table(inf_table, schema=schema)
            inf_avail_cols = {
                c["name"] for c in sa_inspect(engine).get_columns(inf_table, schema=schema)
            }
            inf_source_cols = _required_source_columns(
                prep_cfg, include_target=False, available_cols=inf_avail_cols
            )
            missing_in_inf = [c for c in inf_source_cols if c not in inf_avail_cols]
            if missing_in_inf:
                raise ValueError(
                    f"Data quality gate failed: missing required columns in '{inf_table}': {missing_in_inf}."
                )
            inf_stmt = select(*(column(c) for c in inf_source_cols)).select_from(sa_inf)
            with engine.connect() as conn:
                inf_raw_df = pd.read_sql(inf_stmt, conn)
        elif prediction_source == "null_target":
            inf_source_cols = _required_source_columns(prep_cfg, include_target=False)
            inf_stmt = (
                select(*(column(c) for c in inf_source_cols))
                .select_from(sa_raw)
                .where(target_missing_expr(target_col))
            )
            with engine.connect() as conn:
                inf_raw_df = pd.read_sql(inf_stmt, conn)
    finally:
        engine.dispose()

    print(
        f"[01_features] profile={profile_name} | db={target_label} | "
        f"prediction_source={prediction_source} | train_raw_shape={train_raw_df.shape} | "
        f"inf_raw_shape={inf_raw_df.shape if inf_raw_df is not None else 'fallback'} | "
        f"run_ts={run_paths.run_ts}"
    )

    feature_cols = [id_col, *numeric_features, *categorical_features]
    train_medians: dict[str, float] = {}
    train_final_df: pd.DataFrame | None = None
    class_counts: dict[str, int] = {}
    active_rows = 0

    if len(train_raw_df) > 0:
        train_working = _deduplicate_snapshots(train_raw_df, id_col, snap_col, raw_table)
        _validate_raw_quality(
            train_working,
            prep_cfg,
            base_numeric,
            categorical_features,
            require_target=True,
            require_min_rows=True,
        )
        train_working, train_medians = _clean_feature_columns(
            train_working,
            base_numeric,
            derived_cfg,
            numeric_features,
            categorical_features,
        )

        label_map = {positive_label: 1, negative_label: 0}
        target_series = train_working[target_col].astype(str).str.strip()
        train_working["target"] = target_series.map(label_map)
        if train_working["target"].isna().any():
            unmapped = target_series[train_working["target"].isna()].unique().tolist()
            raise ValueError(f"Unexpected target labels encountered in '{target_col}': {unmapped}")
        train_working["target"] = train_working["target"].astype(int)
        train_working["is_active"] = train_working["target"] == 0

        train_final_df = train_working[[*feature_cols, "target", "is_active"]].copy()
        train_final_df.to_parquet(run_paths.train_features_file, index=False)
        class_counts = {
            str(k): int(v) for k, v in train_final_df["target"].value_counts().sort_index().items()
        }
        active_rows = int(train_final_df["is_active"].sum())
    elif prediction_source == "historical_fallback":
        raise ValueError(
            f"Data quality gate failed: '{raw_table}' has 0 labeled historical rows and 0 unlabeled rows."
        )

    if inf_raw_df is not None:
        inf_working = _deduplicate_snapshots(inf_raw_df, id_col, snap_col, inf_source_name)
        _validate_raw_quality(
            inf_working,
            prep_cfg,
            base_numeric,
            categorical_features,
            require_target=False,
            require_min_rows=False,
        )
        inf_working, _ = _clean_feature_columns(
            inf_working,
            base_numeric,
            derived_cfg,
            numeric_features,
            categorical_features,
            fallback_medians=train_medians,
        )
        inf_working["is_active"] = True
        inf_final_df = inf_working[[*feature_cols, "is_active"]].copy()
    else:
        assert train_final_df is not None
        # Fallback: score historical rows after removing the target/predicted column.
        inf_final_df = train_final_df.drop(columns=["target"]).copy()

    inf_final_df.to_parquet(run_paths.inference_features_file, index=False)
    train_rows = int(len(train_final_df)) if train_final_df is not None else 0
    inference_rows = int(len(inf_final_df))

    write_latest_run_pointer(
        cfg,
        profile_name,
        run_paths.run_ts,
        extra={
            "prediction_source": prediction_source,
            "train_rows": train_rows,
            "inference_rows": inference_rows,
        },
    )

    print(
        f"Saved train_features={train_rows} rows ({run_paths.train_features_file}) | "
        f"inference_features={inference_rows} rows ({run_paths.inference_features_file}) | "
        f"prediction_source={prediction_source} | class_counts={class_counts}"
    )
    return {
        "profile": profile_name,
        "db_target": target_label,
        "run_ts": run_paths.run_ts,
        "prediction_source": prediction_source,
        "train_features_file": str(run_paths.train_features_file),
        "inference_features_file": str(run_paths.inference_features_file),
        "features_file": str(run_paths.train_features_file),
        "rows": train_rows if train_rows > 0 else inference_rows,
        "train_rows": train_rows,
        "inference_rows": inference_rows,
        "active_rows": active_rows if train_rows > 0 else inference_rows,
        "class_counts": class_counts,
    }
