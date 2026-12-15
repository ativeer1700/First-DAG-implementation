"""Manually load source CSV datasets into PostgreSQL (or other SQLAlchemy) profiles outside the pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_pipeline.config import load_config, resolve_path  # noqa: E402
from ml_pipeline.db import (  # noqa: E402
    build_sa_table,
    ensure_output_tables,
    ensure_postgres_database,
    get_engine,
    validate_identifier,
)

DEFAULT_CSV_BY_PROFILE: dict[str, str] = {
    "mfg_postgres": "/opt/airflow/data/MFG10YearTerminationData.csv",
    "ibm_hr_postgres": "/opt/airflow/data/IBM_HR_Employee_Attrition.csv",
}


def load_csv_into_table(
    engine: Any,
    profile_name: str,
    profile_cfg: dict[str, Any],
    table_name: str,
    csv_path_override: str | Path | None = None,
    replace: bool = True,
) -> int:
    """Read a CSV file and write it into the specified table in the profile's database."""
    csv_spec = csv_path_override or DEFAULT_CSV_BY_PROFILE.get(profile_name)
    if not csv_spec:
        raise ValueError(
            f"No CSV path provided for profile '{profile_name}'. Pass --csv /path/to/file.csv."
        )

    csv_path = resolve_path(csv_spec)
    if not csv_path.exists():
        raise FileNotFoundError(f"Source CSV not found at {csv_path}")

    schema = None if engine.dialect.name == "sqlite" else profile_cfg.get("schema")
    if schema:
        validate_identifier(schema, "schema")
    safe_table = validate_identifier(table_name, "table")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"CSV file {csv_path} is empty.")

    df.to_sql(
        name=safe_table,
        con=engine,
        schema=schema,
        if_exists="replace" if replace else "append",
        index=False,
        chunksize=5000,
    )

    sa_tbl = build_sa_table(safe_table, schema=schema)
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(sa_tbl)).scalar_one())


def load_csv_into_raw_table(
    engine: Any,
    profile_name: str,
    profile_cfg: dict[str, Any],
    csv_path_override: str | Path | None = None,
    replace: bool = True,
) -> int:
    """Read a CSV file and write it into the profile's raw source table."""
    raw_table = validate_identifier(profile_cfg["tables"]["raw_table"], "raw_table")
    return load_csv_into_table(
        engine=engine,
        profile_name=profile_name,
        profile_cfg=profile_cfg,
        table_name=raw_table,
        csv_path_override=csv_path_override,
        replace=replace,
    )


def ingest_profile(
    config_path: str,
    db_profile: str | None = None,
    csv_path_override: str | None = None,
    inference_csv_override: str | None = None,
) -> int:
    """Create DB/output tables if missing and manually load CSV rows into raw_table (and optional inference_table)."""
    _, active_profile, profile_cfg = load_config(config_path, db_profile=db_profile)
    ensure_postgres_database(profile_cfg)
    engine, target_label = get_engine(profile_cfg)
    try:
        ensure_output_tables(engine, profile_cfg)
        row_count = load_csv_into_raw_table(
            engine,
            active_profile,
            profile_cfg,
            csv_path_override=csv_path_override,
            replace=True,
        )
        raw_table = profile_cfg["tables"]["raw_table"]
        print(
            f"[seed] profile={active_profile} | db={target_label} | "
            f"table={raw_table} | rows={row_count}"
        )
        if inference_csv_override:
            inf_table = profile_cfg["tables"].get("inference_table")
            if not inf_table:
                raise ValueError(
                    f"--inference-csv was passed, but profile '{active_profile}' has tables.inference_table unset."
                )
            inf_count = load_csv_into_table(
                engine,
                active_profile,
                profile_cfg,
                table_name=str(inf_table),
                csv_path_override=inference_csv_override,
                replace=True,
            )
            print(
                f"[seed] profile={active_profile} | db={target_label} | "
                f"inference_table={inf_table} | rows={inf_count}"
            )
        return row_count
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manually load source CSV datasets into configured database profiles."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--profile",
        default="",
        help="Specific database profile to load; omit to load database.active.",
    )
    parser.add_argument(
        "--csv",
        default="",
        help="Explicit path to raw CSV file to load (uses built-in profile mapping when omitted).",
    )
    parser.add_argument(
        "--inference-csv",
        default="",
        help="Optional explicit path to an unlabeled CSV file for tables.inference_table.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Load datasets for every default profile defined in config.yaml.",
    )
    args = parser.parse_args()

    if args.all:
        cfg, _, _ = load_config(args.config)
        for profile_name in (cfg.get("database") or {}).get("profiles", {}):
            ingest_profile(args.config, db_profile=profile_name)
    else:
        ingest_profile(
            args.config,
            db_profile=args.profile or None,
            csv_path_override=args.csv or None,
            inference_csv_override=args.inference_csv or None,
        )


if __name__ == "__main__":
    main()
