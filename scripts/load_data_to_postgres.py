"""Ingest MFG10YearTerminationData.csv into the dedicated ml-postgres database."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


def load_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a .env file without extra dependencies."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def get_ml_engine(project_root: Path | None = None) -> tuple[Engine, str]:
    """Create a SQLAlchemy Engine connected to host-mapped ml-postgres (port 5433)."""
    root = project_root or Path(__file__).resolve().parents[1]
    env_vars = load_dotenv_file(root / ".env")
    pg_user = os.environ.get("ML_PG_USER") or env_vars.get("ML_PG_USER", "mluser")
    pg_password = os.environ.get("ML_PG_PASSWORD") or env_vars.get(
        "ML_PG_PASSWORD", "mlpassword"
    )
    pg_db = os.environ.get("ML_PG_DB") or env_vars.get("ML_PG_DB", "mldb")
    pg_host = os.environ.get("ML_PG_HOST", "localhost")
    pg_port = os.environ.get("ML_PG_PORT", "5433")

    db_uri = (
        f"postgresql+psycopg2://{quote_plus(pg_user)}:{quote_plus(pg_password)}"
        f"@{pg_host}:{pg_port}/{pg_db}"
    )
    return create_engine(db_uri), f"{pg_host}:{pg_port}/{pg_db}"


def ingest_raw_csv(project_root: Path | None = None) -> int:
    """Load data/MFG10YearTerminationData.csv into raw_employee_terminations and verify row count."""
    root = project_root or Path(__file__).resolve().parents[1]
    csv_path = root / "data" / "MFG10YearTerminationData.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV dataset not found at {csv_path}")

    print(f"Reading CSV from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded CSV shape: {df.shape}")

    engine, target_label = get_ml_engine(root)
    table_name = "raw_employee_terminations"

    print(f"Writing to PostgreSQL ({target_label}) table '{table_name}'...")
    df.to_sql(
        name=table_name,
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=5000,
    )

    with engine.connect() as conn:
        row_count = int(conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar_one())

    print(f"Verified PostgreSQL table '{table_name}' row count: {row_count}")
    if row_count != len(df):
        raise RuntimeError(
            f"Row count mismatch: CSV had {len(df)} rows, Postgres has {row_count}"
        )
    return row_count


def main() -> None:
    ingest_raw_csv()


if __name__ == "__main__":
    main()
