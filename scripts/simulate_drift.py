"""Simulate or restore numeric feature drift in raw_employee_terminations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data_to_postgres import get_ml_engine, ingest_raw_csv  # noqa: E402


def apply_drift() -> None:
    """Shift age (+12) and length_of_service (+6) in raw_employee_terminations."""
    engine, target_label = get_ml_engine()
    table = "raw_employee_terminations"
    stats_sql = text(
        f"SELECT COUNT(*), ROUND(AVG(age)::numeric, 2), ROUND(AVG(length_of_service)::numeric, 2) "
        f"FROM {table}"
    )

    with engine.begin() as conn:
        before = conn.execute(stats_sql).fetchone()
        conn.execute(
            text(
                f"UPDATE {table} SET age = age + 12, length_of_service = length_of_service + 6"
            )
        )
        after = conn.execute(stats_sql).fetchone()

    print(f"Applied drift to {table} on {target_label}")
    print(f"  Before: rows={before[0]}, avg_age={before[1]}, avg_los={before[2]}")
    print(f"  After:  rows={after[0]}, avg_age={after[1]}, avg_los={after[2]}")


def restore_clean_data() -> None:
    """Reload the original clean MFG10YearTerminationData.csv into raw_employee_terminations."""
    row_count = ingest_raw_csv()
    print(f"Restored clean raw_employee_terminations dataset ({row_count} rows).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate or restore data drift in ml-postgres (raw_employee_terminations)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "apply",
        help="Shift age (+12) and length_of_service (+6) to exceed KS drift threshold.",
    )
    subparsers.add_parser(
        "restore",
        help="Reload clean data/MFG10YearTerminationData.csv (49,653 rows).",
    )
    args = parser.parse_args()

    if args.command == "apply":
        apply_drift()
    elif args.command == "restore":
        restore_clean_data()


if __name__ == "__main__":
    main()
