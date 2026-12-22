"""Optional CLI helper to materialize an 80/20 monthly test table in PostgreSQL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_pipeline.config import load_config  # noqa: E402
from ml_pipeline.db import build_sa_table, get_engine, validate_identifier  # noqa: E402
from ml_pipeline.features import _deduplicate_snapshots  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split raw_table into 80% historical training rows and a 20% target-stripped "
            "monthly inference table inside the active profile database."
        )
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--profile",
        default="",
        help="Database profile override; omit to use database.active.",
    )
    parser.add_argument(
        "--inference-table",
        required=True,
        help="Target monthly table name for the 20% target-stripped inference slice (e.g. march_2026).",
    )
    parser.add_argument(
        "--replace-raw",
        action="store_true",
        help="Also overwrite raw_table with the remaining 80% historical slice (prevents overlap).",
    )
    parser.add_argument(
        "--drop-target",
        action="store_true",
        help="Drop target_column in the monthly inference table instead of setting it to NULL.",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    _, profile_name, profile_cfg = load_config(args.config, db_profile=args.profile or None)
    prep_cfg = profile_cfg["preprocessing"]
    raw_table = validate_identifier(profile_cfg["tables"]["raw_table"], "raw_table")
    inf_table = validate_identifier(args.inference_table, "inference_table")
    id_col = prep_cfg["id_column"]
    target_col = prep_cfg["target_column"]
    snap_col = prep_cfg.get("snapshot_date_column")

    engine, target_label = get_engine(profile_cfg)
    try:
        schema = None if engine.dialect.name == "sqlite" else profile_cfg.get("schema")
        sa_raw = build_sa_table(raw_table, schema=schema)
        with engine.connect() as conn:
            df = pd.read_sql(select("*").select_from(sa_raw), conn)

        dedup_df = _deduplicate_snapshots(df, id_col, snap_col, raw_table)
        strat = (
            dedup_df[target_col]
            if target_col in dedup_df.columns and dedup_df[target_col].nunique() >= 2
            else None
        )
        hist_df, inf_df = train_test_split(
            dedup_df,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=strat,
        )

        inf_out = inf_df.copy()
        if target_col in inf_out.columns:
            if args.drop_target:
                inf_out = inf_out.drop(columns=[target_col])
            else:
                inf_out[target_col] = None

        inf_out.to_sql(
            name=inf_table,
            con=engine,
            schema=schema,
            if_exists="replace",
            index=False,
            chunksize=5000,
        )
        print(
            f"[prepare_monthly_split] profile={profile_name} | db={target_label} | "
            f"created monthly table '{inf_table}' with {len(inf_out)} unlabeled rows."
        )

        if args.replace_raw:
            hist_df.to_sql(
                name=raw_table,
                con=engine,
                schema=schema,
                if_exists="replace",
                index=False,
                chunksize=5000,
            )
            print(
                f"[prepare_monthly_split] updated '{raw_table}' with {len(hist_df)} historical rows."
            )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
