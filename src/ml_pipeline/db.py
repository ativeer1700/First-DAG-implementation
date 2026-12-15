"""Database-agnostic SQLAlchemy connector, identifier safety, DDL bootstrap, and preflight checks."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    cast,
    column,
    create_engine,
    func,
    inspect,
    or_,
    select,
    text,
)
from sqlalchemy.engine import Engine, URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.sql import quoted_name, table as sa_table

from ml_pipeline.config import PROJECT_ROOT, load_config, resolve_path

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SourceTableError(RuntimeError):
    """Raised when a configured database or raw source input table is missing or empty."""


def load_dotenv_file(env_path: Path | None = None) -> dict[str, str]:
    """Parse KEY=VALUE lines from `.env` for host CLI execution without extra dependencies."""
    target = env_path or (PROJECT_ROOT / ".env")
    values: dict[str, str] = {}
    if not target.exists():
        return values
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def validate_identifier(name: str, kind: str = "identifier") -> str:
    """Validate SQL table/schema/column names to prevent unsafe SQL interpolation."""
    if not name or not _IDENT_RE.match(name):
        raise ValueError(f"Unsafe SQL {kind}: '{name}'. Allowed pattern: ^[A-Za-z_][A-Za-z0-9_]*$")
    return name


def build_sa_table(table_name: str, schema: str | None = None):
    """Build a properly quoted SQLAlchemy table clause without raw f-string SQL."""
    safe_table = validate_identifier(table_name, "table")
    safe_schema = validate_identifier(schema, "schema") if schema else None
    return sa_table(
        quoted_name(safe_table, quote=True),
        schema=quoted_name(safe_schema, quote=True) if safe_schema else None,
    )


def target_present_expr(target_col: str):
    """SQLAlchemy expression matching rows with a non-null, non-empty target label."""
    safe_col = validate_identifier(target_col, "target_column")
    col = column(quoted_name(safe_col, quote=True))
    return and_(col.is_not(None), func.trim(cast(col, String)) != "")


def target_missing_expr(target_col: str):
    """SQLAlchemy expression matching unlabeled prediction rows (NULL or blank target)."""
    safe_col = validate_identifier(target_col, "target_column")
    col = column(quoted_name(safe_col, quote=True))
    return or_(col.is_(None), func.trim(cast(col, String)) == "")


def _lookup_env(key: str, env_vars: dict[str, str], default: str = "") -> str:
    return os.environ.get(key) or env_vars.get(key, default)


def _try_airflow_connection(conn_id: str) -> Any | None:
    if not conn_id:
        return None
    try:
        from airflow.hooks.base import BaseHook

        return BaseHook.get_connection(conn_id)
    except Exception:
        return None


def build_db_url(profile_cfg: dict[str, Any]) -> tuple[URL, str]:
    """Construct a SQLAlchemy URL and password-masked display label from a DB profile."""
    dialect = str(profile_cfg.get("dialect", "postgresql+psycopg2")).strip()
    if dialect.startswith("sqlite"):
        db_path = str(profile_cfg.get("database", ":memory:"))
        if db_path != ":memory:":
            db_path = str(resolve_path(db_path))
        url = URL.create(drivername=dialect, database=db_path)
        return url, f"{dialect}:///{db_path}"

    conn_id = str(profile_cfg.get("airflow_conn_id", "")).strip()
    af_conn = _try_airflow_connection(conn_id)
    if af_conn is not None:
        conn_type = af_conn.conn_type or dialect
        driver = conn_type if "+" in conn_type else dialect
        url = URL.create(
            drivername=driver,
            username=af_conn.login,
            password=af_conn.password,
            host=af_conn.host,
            port=af_conn.port,
            database=af_conn.schema or profile_cfg.get("database"),
        )
        label = f"{driver}://{af_conn.host}:{af_conn.port}/{url.database} (conn_id={conn_id})"
        return url, label

    env_vars = load_dotenv_file()
    user_env = str(profile_cfg.get("user_env", "ML_PG_USER"))
    pass_env = str(profile_cfg.get("password_env", "ML_PG_PASSWORD"))
    username = _lookup_env(user_env, env_vars, "mluser")
    password = _lookup_env(pass_env, env_vars, "mlpassword")

    host = str(profile_cfg.get("host", "ml-postgres"))
    port = int(profile_cfg.get("port", 5432))
    database = str(profile_cfg["database"])

    # When executing CLI scripts on the host rather than inside Docker, translate container DNS.
    if not Path("/opt/airflow").exists() and host == "ml-postgres":
        host = _lookup_env("ML_PG_HOST", env_vars, "localhost")
        port = int(_lookup_env("ML_PG_PORT", env_vars, "5433"))

    url = URL.create(
        drivername=dialect,
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
    )
    schema = profile_cfg.get("schema")
    schema_suffix = f" (schema={schema})" if schema else ""
    label = f"{dialect}://{host}:{port}/{database}{schema_suffix}"
    return url, label


def ensure_postgres_database(profile_cfg: dict[str, Any]) -> None:
    """Create the target Postgres database if it does not exist on an existing cluster volume."""
    dialect = str(profile_cfg.get("dialect", ""))
    target_db = str(profile_cfg.get("database", ""))
    if not dialect.startswith("postgresql") or not target_db or target_db == "postgres":
        return

    url, _ = build_db_url(profile_cfg)
    probe_engine = create_engine(url, pool_pre_ping=True)
    try:
        with probe_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return
    except OperationalError as exc:
        msg = str(exc).lower()
        if "does not exist" not in msg:
            raise
    finally:
        probe_engine.dispose()

    safe_db = validate_identifier(target_db, "database")
    admin_url = url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db_name"),
                {"db_name": safe_db},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{safe_db}"'))
    finally:
        admin_engine.dispose()


def get_engine(profile_cfg: dict[str, Any]) -> tuple[Engine, str]:
    """Create a SQLAlchemy Engine with pre-ping health checking."""
    url, label = build_db_url(profile_cfg)
    engine = create_engine(url, pool_pre_ping=True)
    return engine, label


def _prediction_columns() -> list[Column]:
    return [
        Column("db_profile", String(128), nullable=True),
        Column("record_id", String(128), nullable=True),
        Column("is_active", Boolean, nullable=True),
        Column("predicted_termination", Integer, nullable=True),
        Column("termination_probability", Float, nullable=True),
        Column("model_version", String(256), nullable=True),
        Column("inference_run_ts", String(256), nullable=True),
        Column("predicted_at", String(64), nullable=True),
        Column("prediction_source", String(64), nullable=True),
    ]


def _monitoring_columns() -> list[Column]:
    return [
        Column("run_ts", String(256), nullable=True),
        Column("db_profile", String(128), nullable=True),
        Column("checked_at", String(64), nullable=True),
        Column("prediction_source", String(64), nullable=True),
        Column("inference_rows", Integer, nullable=True),
        Column("max_ks_stat", Float, nullable=True),
        Column("max_psi", Float, nullable=True),
        Column("max_js_distance", Float, nullable=True),
        Column("prediction_ks_stat", Float, nullable=True),
        Column("ks_threshold", Float, nullable=True),
        Column("psi_threshold", Float, nullable=True),
        Column("drift_detected", Boolean, nullable=True),
        Column("drifted_features", Text, nullable=True),
        Column("drifted_categories", Text, nullable=True),
        Column("prediction_drift_detected", Boolean, nullable=True),
        Column("details_json", Text, nullable=True),
    ]


def _sync_missing_columns(
    engine: Engine,
    table_name: str,
    schema: str | None,
    desired_columns: list[Column],
) -> None:
    """Safely add newly introduced columns if an existing table predates this schema."""
    inspector = inspect(engine)
    existing = {col["name"] for col in inspector.get_columns(table_name, schema=schema)}
    preparer = engine.dialect.identifier_preparer
    qualified = preparer.quote(table_name)
    if schema:
        qualified = f"{preparer.quote(schema)}.{qualified}"

    with engine.begin() as conn:
        for col in desired_columns:
            if col.name in existing:
                continue
            col_type_sql = col.type.compile(dialect=engine.dialect)
            col_name_sql = preparer.quote(col.name)
            conn.execute(text(f"ALTER TABLE {qualified} ADD COLUMN {col_name_sql} {col_type_sql}"))


def ensure_output_tables(engine: Engine, profile_cfg: dict[str, Any]) -> None:
    """Create predictions and monitoring tables (and indexes) if missing."""
    schema = profile_cfg.get("schema")
    if engine.dialect.name == "sqlite":
        schema = None
    elif schema:
        validate_identifier(schema, "schema")

    tables_cfg = profile_cfg["tables"]
    pred_table_name = validate_identifier(tables_cfg["predictions_table"], "predictions_table")
    mon_table_name = validate_identifier(tables_cfg["monitoring_table"], "monitoring_table")

    metadata = MetaData(schema=schema)
    pred_cols = _prediction_columns()
    mon_cols = _monitoring_columns()

    pred_table = Table(pred_table_name, metadata, *pred_cols)
    mon_table = Table(mon_table_name, metadata, *mon_cols)

    Index(f"idx_{pred_table_name}_run_profile", pred_table.c.db_profile, pred_table.c.inference_run_ts)
    Index(f"idx_{pred_table_name}_record_id", pred_table.c.record_id)
    Index(f"idx_{mon_table_name}_profile_ts", mon_table.c.db_profile, mon_table.c.checked_at)

    metadata.create_all(engine, checkfirst=True)
    _sync_missing_columns(engine, pred_table_name, schema, pred_cols)
    _sync_missing_columns(engine, mon_table_name, schema, mon_cols)


def inspect_source_data_split(
    engine: Engine,
    profile_cfg: dict[str, Any],
    target_label: str = "database",
) -> dict[str, Any]:
    """Validate source tables exist and inspect how historical training vs. new prediction rows route."""
    tables_cfg = profile_cfg["tables"]
    raw_table = validate_identifier(tables_cfg["raw_table"], "raw_table")
    inf_table_raw = tables_cfg.get("inference_table")
    inference_table = (
        validate_identifier(str(inf_table_raw).strip(), "inference_table")
        if inf_table_raw and str(inf_table_raw).strip()
        else None
    )

    schema = None if engine.dialect.name == "sqlite" else profile_cfg.get("schema")
    inspector = inspect(engine)

    if not inspector.has_table(raw_table, schema=schema):
        raise SourceTableError(
            f"Source input table '{raw_table}' in {target_label} is missing. "
            f"Populate '{raw_table}' before running the pipeline."
        )

    sa_raw = build_sa_table(raw_table, schema=schema)
    with engine.connect() as conn:
        raw_rows = int(conn.execute(select(func.count()).select_from(sa_raw)).scalar_one())

    if raw_rows <= 0:
        raise SourceTableError(
            f"Source input table '{raw_table}' in {target_label} is empty (0 rows). "
            f"Populate '{raw_table}' before running the pipeline."
        )

    inference_table_rows = 0
    if inference_table:
        if not inspector.has_table(inference_table, schema=schema):
            raise SourceTableError(
                f"Configured inference table '{inference_table}' in {target_label} is missing. "
                f"Populate '{inference_table}' or set tables.inference_table to null in config.yaml."
            )
        sa_inf = build_sa_table(inference_table, schema=schema)
        with engine.connect() as conn:
            inference_table_rows = int(
                conn.execute(select(func.count()).select_from(sa_inf)).scalar_one()
            )

    target_col = (profile_cfg.get("preprocessing") or {}).get("target_column")
    raw_cols = {c["name"] for c in inspector.get_columns(raw_table, schema=schema)}
    if target_col and target_col in raw_cols:
        with engine.connect() as conn:
            labeled_rows = int(
                conn.execute(
                    select(func.count())
                    .select_from(sa_raw)
                    .where(target_present_expr(target_col))
                ).scalar_one()
            )
        unlabeled_raw_rows = raw_rows - labeled_rows
    else:
        labeled_rows = raw_rows
        unlabeled_raw_rows = 0

    if inference_table and inference_table_rows > 0:
        prediction_source = "inference_table"
    elif unlabeled_raw_rows > 0:
        prediction_source = "null_target"
    else:
        prediction_source = "historical_fallback"

    return {
        "raw_table": raw_table,
        "inference_table": inference_table,
        "raw_rows": raw_rows,
        "labeled_training_rows": labeled_rows,
        "unlabeled_raw_rows": unlabeled_raw_rows,
        "inference_table_rows": inference_table_rows,
        "prediction_source": prediction_source,
    }


def bootstrap_and_preflight(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    db_profile: str | None = None,
) -> dict[str, Any]:
    """Verify DB connectivity, validate populated source tables (no synthetic seeding), and ensure output tables exist."""
    _, active_profile, profile_cfg = load_config(config_path, db_profile=db_profile)
    engine, target_label = get_engine(profile_cfg)

    try:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except OperationalError as exc:
            if "does not exist" in str(exc).lower():
                raise SourceTableError(
                    f"Target database in {target_label} does not exist; ensure the database and "
                    f"source input tables are provisioned before running the pipeline."
                ) from exc
            raise

        split_info = inspect_source_data_split(engine, profile_cfg, target_label=target_label)
        ensure_output_tables(engine, profile_cfg)

        return {
            "active_profile": active_profile,
            "target": target_label,
            **split_info,
        }
    finally:
        engine.dispose()
