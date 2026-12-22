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
    bindparam,
    cast,
    column,
    create_engine,
    func,
    inspect,
    or_,
    select,
    text,
    update,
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


def _in_place_prediction_columns() -> list[Column]:
    return [
        Column("predicted_termination", Integer, nullable=True),
        Column("termination_probability", Float, nullable=True),
        Column("model_version", String(256), nullable=True),
        Column("inference_run_ts", String(256), nullable=True),
        Column("predicted_at", String(64), nullable=True),
    ]


def _required_discovery_columns(profile_cfg: dict[str, Any]) -> set[str]:
    prep_cfg = profile_cfg.get("preprocessing") or {}
    id_col = str(prep_cfg.get("id_column") or "").strip()
    if not id_col:
        return set()
    cols: set[str] = {id_col}
    derived = prep_cfg.get("derived_features") or []
    derived_names = {str(item["name"]) for item in derived if "name" in item}
    for item in derived:
        if "left" in item:
            cols.add(str(item["left"]))
        if "right" in item:
            cols.add(str(item["right"]))
    for col in prep_cfg.get("numeric_features") or []:
        if col not in derived_names:
            cols.add(str(col))
    for col in prep_cfg.get("categorical_features") or []:
        cols.add(str(col))
    return cols


def _ignored_discovery_tables(profile_cfg: dict[str, Any]) -> set[str]:
    tables_cfg = profile_cfg.get("tables") or {}
    ignored = {
        str(tables_cfg.get("predictions_table") or "").strip(),
        str(tables_cfg.get("monitoring_table") or "").strip(),
        "alembic_version",
    }
    return {name for name in ignored if name}


def _coerce_id_value(raw_val: Any, col_type: Any) -> Any:
    if isinstance(col_type, Integer):
        return int(float(raw_val))
    if isinstance(col_type, Float):
        return float(raw_val)
    return str(raw_val)


def publish_predictions_in_place(
    engine: Engine,
    schema: str | None,
    target_table: str,
    id_col: str,
    staged_df: Any,
    target_col: str | None = None,
    only_missing_target: bool = False,
) -> int:
    """Add prediction columns to target_table if missing and update predictions in-place."""
    safe_table = validate_identifier(target_table, "target_table")
    safe_id_col = validate_identifier(id_col, "id_column")
    pred_cols = _in_place_prediction_columns()
    _sync_missing_columns(engine, safe_table, schema, pred_cols)

    reflected = Table(safe_table, MetaData(), schema=schema, autoload_with=engine)
    id_sa_col = reflected.c[safe_id_col]
    id_col_type = id_sa_col.type

    payload_rows: list[dict[str, Any]] = []
    for rec in staged_df.to_dict(orient="records"):
        payload_rows.append(
            {
                "b_id": _coerce_id_value(rec["record_id"], id_col_type),
                "b_pred": int(rec["predicted_termination"]),
                "b_prob": float(rec["termination_probability"]),
                "b_ver": str(rec["model_version"]),
                "b_run": str(rec["inference_run_ts"]),
                "b_ts": str(rec["predicted_at"]),
            }
        )

    if not payload_rows:
        return 0

    where_clause = id_sa_col == bindparam("b_id")
    if only_missing_target and target_col and target_col in reflected.c:
        safe_target = validate_identifier(target_col, "target_column")
        t_col = reflected.c[safe_target]
        where_clause = and_(
            where_clause,
            or_(t_col.is_(None), func.trim(cast(t_col, String)) == ""),
        )

    stmt = (
        update(reflected)
        .where(where_clause)
        .values(
            {
                reflected.c["predicted_termination"]: bindparam("b_pred"),
                reflected.c["termination_probability"]: bindparam("b_prob"),
                reflected.c["model_version"]: bindparam("b_ver"),
                reflected.c["inference_run_ts"]: bindparam("b_run"),
                reflected.c["predicted_at"]: bindparam("b_ts"),
            }
        )
    )
    with engine.begin() as conn:
        conn.execute(stmt, payload_rows)
    return len(payload_rows)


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
    inference_table_override: str | None = None,
) -> dict[str, Any]:
    """Validate source tables, auto-discover monthly unlabeled vs. historical tables, and route splits."""
    tables_cfg = profile_cfg["tables"]
    raw_table = validate_identifier(tables_cfg["raw_table"], "raw_table")
    predictions_table = validate_identifier(tables_cfg["predictions_table"], "predictions_table")
    override_inf = (inference_table_override or "").strip()
    config_inf = str(tables_cfg.get("inference_table") or "").strip()
    explicit_inf_raw = override_inf or config_inf
    explicit_inf_table = (
        validate_identifier(explicit_inf_raw, "inference_table") if explicit_inf_raw else None
    )
    auto_discover = bool(tables_cfg.get("auto_discover_inference", True))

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

    target_col = (profile_cfg.get("preprocessing") or {}).get("target_column")
    required_discovery_cols = _required_discovery_columns(profile_cfg)
    ignored_tables = _ignored_discovery_tables(profile_cfg)

    def _inspect_table_counts(tbl_name: str) -> dict[str, Any]:
        sa_tbl = build_sa_table(tbl_name, schema=schema)
        cols = {c["name"] for c in inspector.get_columns(tbl_name, schema=schema)}
        with engine.connect() as conn:
            total = int(conn.execute(select(func.count()).select_from(sa_tbl)).scalar_one())
            if total == 0:
                return {
                    "table": tbl_name,
                    "cols": cols,
                    "total_rows": 0,
                    "labeled_rows": 0,
                    "unlabeled_rows": 0,
                    "unpredicted_rows": 0,
                }
            if target_col and target_col in cols:
                labeled = int(
                    conn.execute(
                        select(func.count())
                        .select_from(sa_tbl)
                        .where(target_present_expr(target_col))
                    ).scalar_one()
                )
            else:
                labeled = 0 if (tbl_name != raw_table and target_col) else total
            unlabeled = total - labeled

            if "predicted_termination" in cols:
                pred_col = column(quoted_name("predicted_termination", quote=True))
                pred_missing = pred_col.is_(None)
                if target_col and target_col in cols and labeled > 0:
                    unpredicted = int(
                        conn.execute(
                            select(func.count())
                            .select_from(sa_tbl)
                            .where(and_(target_missing_expr(target_col), pred_missing))
                        ).scalar_one()
                    )
                else:
                    unpredicted = int(
                        conn.execute(
                            select(func.count()).select_from(sa_tbl).where(pred_missing)
                        ).scalar_one()
                    )
            else:
                unpredicted = unlabeled
        return {
            "table": tbl_name,
            "cols": cols,
            "total_rows": total,
            "labeled_rows": labeled,
            "unlabeled_rows": unlabeled,
            "unpredicted_rows": unpredicted,
        }

    raw_stats = _inspect_table_counts(raw_table)
    historical_tables: list[str] = [raw_table] if raw_stats["labeled_rows"] > 0 else []
    unlabeled_candidates: list[dict[str, Any]] = []

    if required_discovery_cols:
        all_tables = sorted(inspector.get_table_names(schema=schema))
        for tbl in all_tables:
            if tbl == raw_table or tbl in ignored_tables:
                continue
            try:
                validate_identifier(tbl, "table")
            except ValueError:
                continue
            cols = {c["name"] for c in inspector.get_columns(tbl, schema=schema)}
            if not required_discovery_cols.issubset(cols):
                continue
            if explicit_inf_table and tbl == explicit_inf_table:
                continue
            stats = _inspect_table_counts(tbl)
            if stats["total_rows"] <= 0:
                continue
            if stats["labeled_rows"] > 0:
                historical_tables.append(tbl)
            if stats["unlabeled_rows"] > 0:
                unlabeled_candidates.append(stats)

    selected_inference_table: str | None = None
    inference_table_rows = 0

    if explicit_inf_table:
        if not inspector.has_table(explicit_inf_table, schema=schema):
            raise SourceTableError(
                f"Configured inference table '{explicit_inf_table}' in {target_label} is missing. "
                f"Populate '{explicit_inf_table}' or leave inference_table blank in config/params."
            )
        inf_stats = _inspect_table_counts(explicit_inf_table)
        inference_table_rows = inf_stats["total_rows"]
        if override_inf and inference_table_rows <= 0:
            raise SourceTableError(
                f"Selected inference table '{explicit_inf_table}' in {target_label} is empty (0 rows)."
            )
        if inference_table_rows > 0:
            selected_inference_table = explicit_inf_table
    elif auto_discover and unlabeled_candidates:
        pending = [c for c in unlabeled_candidates if c["unpredicted_rows"] > 0]
        if len(pending) == 1:
            selected_inference_table = pending[0]["table"]
            inference_table_rows = pending[0]["total_rows"]
        elif len(pending) > 1:
            names = ", ".join(c["table"] for c in pending)
            raise SourceTableError(
                f"Multiple unpredicted monthly tables found in {target_label}: [{names}]. "
                "Specify the `inference_table` parameter when triggering the DAG."
            )
        elif len(unlabeled_candidates) == 1:
            selected_inference_table = unlabeled_candidates[0]["table"]
            inference_table_rows = unlabeled_candidates[0]["total_rows"]
        else:
            names = ", ".join(c["table"] for c in unlabeled_candidates)
            raise SourceTableError(
                f"Multiple unlabeled tables found in {target_label} ({names}) and all already have "
                "predictions. Specify `inference_table` explicitly to re-score a specific month."
            )

    labeled_rows = raw_stats["labeled_rows"]
    unlabeled_raw_rows = raw_stats["unlabeled_rows"]

    if selected_inference_table and inference_table_rows > 0:
        prediction_source = "inference_table"
        prediction_target_table = selected_inference_table
    elif unlabeled_raw_rows > 0:
        prediction_source = "null_target"
        prediction_target_table = raw_table
    else:
        prediction_source = "split_80_20"
        prediction_target_table = predictions_table

    return {
        "raw_table": raw_table,
        "inference_table": selected_inference_table,
        "historical_tables": historical_tables,
        "discovered_unlabeled_tables": [c["table"] for c in unlabeled_candidates],
        "prediction_target_table": prediction_target_table,
        "raw_rows": raw_rows,
        "labeled_training_rows": labeled_rows,
        "unlabeled_raw_rows": unlabeled_raw_rows,
        "inference_table_rows": inference_table_rows,
        "prediction_source": prediction_source,
    }


def bootstrap_and_preflight(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    db_profile: str | None = None,
    inference_table: str | None = None,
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

        split_info = inspect_source_data_split(
            engine,
            profile_cfg,
            target_label=target_label,
            inference_table_override=inference_table,
        )
        ensure_output_tables(engine, profile_cfg)

        return {
            "active_profile": active_profile,
            "target": target_label,
            **split_info,
        }
    finally:
        engine.dispose()
