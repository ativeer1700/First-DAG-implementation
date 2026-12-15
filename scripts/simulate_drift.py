"""Simulate or restore feature drift for the active (or selected) database profile."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import MetaData, Table, func, select, update

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from load_data_to_postgres import load_csv_into_raw_table  # noqa: E402
from ml_pipeline.config import load_config  # noqa: E402
from ml_pipeline.db import get_engine, validate_identifier  # noqa: E402


def apply_drift(config_path: str, db_profile: str | None = None) -> None:
    """Apply controlled distribution shifts (numeric + categorical where applicable)."""
    _, profile_name, profile_cfg = load_config(config_path, db_profile=db_profile)
    engine, target_label = get_engine(profile_cfg)
    raw_table = validate_identifier(profile_cfg["tables"]["raw_table"], "raw_table")
    schema = None if engine.dialect.name == "sqlite" else profile_cfg.get("schema")
    sa_tbl = Table(raw_table, MetaData(), schema=schema, autoload_with=engine)

    try:
        if profile_name == "ibm_hr_postgres":
            stmt = update(sa_tbl).values(
                {
                    sa_tbl.c["Age"]: sa_tbl.c["Age"] + 12,
                    sa_tbl.c["MonthlyIncome"]: sa_tbl.c["MonthlyIncome"] + 4500,
                    sa_tbl.c["YearsAtCompany"]: sa_tbl.c["YearsAtCompany"] + 5,
                    sa_tbl.c["OverTime"]: "Yes",
                }
            )
            stat_cols = [
                func.count(),
                func.avg(sa_tbl.c["Age"]),
                func.avg(sa_tbl.c["MonthlyIncome"]),
            ]
        else:
            stmt = update(sa_tbl).values(
                {
                    sa_tbl.c["age"]: sa_tbl.c["age"] + 12,
                    sa_tbl.c["length_of_service"]: sa_tbl.c["length_of_service"] + 6,
                }
            )
            stat_cols = [
                func.count(),
                func.avg(sa_tbl.c["age"]),
                func.avg(sa_tbl.c["length_of_service"]),
            ]

        stats_q = select(*stat_cols).select_from(sa_tbl)
        with engine.begin() as conn:
            before = conn.execute(stats_q).fetchone()
            conn.execute(stmt)
            after = conn.execute(stats_q).fetchone()

        print(f"Applied drift to {raw_table} (profile={profile_name}, db={target_label})")
        print(f"  Before: rows={before[0]}, metric1_avg={float(before[1]):.2f}, metric2_avg={float(before[2]):.2f}")
        print(f"  After:  rows={after[0]}, metric1_avg={float(after[1]):.2f}, metric2_avg={float(after[2]):.2f}")
    finally:
        engine.dispose()


def restore_clean_data(config_path: str, db_profile: str | None = None) -> None:
    """Reload the original clean dataset for the active (or selected) profile."""
    _, profile_name, profile_cfg = load_config(config_path, db_profile=db_profile)
    engine, target_label = get_engine(profile_cfg)
    try:
        row_count = load_csv_into_raw_table(engine, profile_name, profile_cfg, replace=True)
        print(
            f"Restored clean dataset for profile={profile_name} on {target_label} ({row_count} rows)."
        )
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate or restore data drift on the configured ML database profile."
    )
    parser.add_argument(
        "command",
        choices=["apply", "restore"],
        help="apply = inject drift; restore = reload clean seed CSV",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--profile",
        default="",
        help="Database profile override; omit to target database.active.",
    )
    args = parser.parse_args()

    profile = args.profile or None
    if args.command == "apply":
        apply_drift(args.config, db_profile=profile)
    else:
        restore_clean_data(args.config, db_profile=profile)


if __name__ == "__main__":
    main()
