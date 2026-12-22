"""Configuration loading, path resolution, and run/model directory helpers."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RunPaths:
    """Run-scoped artifact paths so concurrent or repeated runs never collide."""

    profile: str
    run_ts: str
    run_dir: Path
    train_features_file: Path
    inference_features_file: Path
    features_file: Path
    staged_predictions_file: Path
    gate_report_file: Path
    drift_report_file: Path
    latest_pointer_file: Path


@dataclass(frozen=True)
class ModelPaths:
    """Profile-scoped champion and versioned model artifact paths."""

    profile: str
    profile_dir: Path
    champion_dir: Path
    champion_model_file: Path
    champion_ref_features_file: Path
    champion_ref_predictions_file: Path
    champion_metadata_file: Path
    versions_dir: Path
    version_dir: Path | None
    version_model_file: Path | None
    version_ref_features_file: Path | None
    version_ref_predictions_file: Path | None
    version_metadata_file: Path | None


@dataclass(frozen=True)
class MLflowConfig:
    """Resolved MLflow tracking and Model Registry settings for a profile."""

    enabled: bool
    tracking_uri: str
    experiment_name: str
    registered_model_name: str
    strict: bool
    request_timeout_sec: int


def sanitize_run_id(run_id: str) -> str:
    """Convert Airflow run IDs into filesystem-safe identifiers."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(run_id).strip())
    return cleaned.strip("_") or "manual"


def resolve_path(path_str: str | Path) -> Path:
    """Resolve `/opt/airflow/...` container paths transparently on both Docker and host."""
    raw = str(path_str)
    path = Path(raw)
    if path.exists() or Path("/opt/airflow").exists():
        return path
    prefix = "/opt/airflow/"
    if raw.startswith(prefix):
        return PROJECT_ROOT / raw[len(prefix) :]
    if raw == "/opt/airflow":
        return PROJECT_ROOT
    return path


def load_config(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    db_profile: str | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Load config.yaml and resolve the active (or overridden) database profile."""
    cfg_file = resolve_path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    db_section = cfg.get("database") or {}
    profiles = db_section.get("profiles") or {}

    override = (db_profile or "").strip()
    active_name = override or str(db_section.get("active", "")).strip()
    if not active_name:
        raise ValueError("No active database profile configured in config.yaml (database.active).")
    if active_name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise KeyError(
            f"Database profile '{active_name}' not found in config.yaml. Available: [{available}]"
        )

    return cfg, active_name, profiles[active_name]


def get_run_paths(cfg: dict[str, Any], profile_name: str, run_ts: str) -> RunPaths:
    """Return run-isolated artifact paths under `paths.runs_dir/<profile>/<safe_run_ts>`."""
    paths_cfg = cfg.get("paths") or {}
    runs_root = resolve_path(paths_cfg.get("runs_dir", "/opt/airflow/data/runs"))
    safe_ts = sanitize_run_id(run_ts)
    profile_root = runs_root / profile_name
    run_dir = profile_root / safe_ts
    return RunPaths(
        profile=profile_name,
        run_ts=safe_ts,
        run_dir=run_dir,
        train_features_file=run_dir / "train_features.parquet",
        inference_features_file=run_dir / "inference_features.parquet",
        features_file=run_dir / "train_features.parquet",
        staged_predictions_file=run_dir / "staged_predictions.parquet",
        gate_report_file=run_dir / "train_gate.json",
        drift_report_file=run_dir / "drift_status.json",
        latest_pointer_file=profile_root / "_latest_run.json",
    )


def get_model_paths(
    cfg: dict[str, Any],
    profile_name: str,
    run_ts: str | None = None,
) -> ModelPaths:
    """Return profile-isolated champion and optional versioned model paths."""
    paths_cfg = cfg.get("paths") or {}
    models_root = resolve_path(paths_cfg.get("models_dir", "/opt/airflow/data/models"))
    profile_dir = models_root / profile_name
    champion_dir = profile_dir / "champion"
    versions_dir = profile_dir / "versions"

    version_dir: Path | None = None
    if run_ts:
        version_dir = versions_dir / sanitize_run_id(run_ts)

    return ModelPaths(
        profile=profile_name,
        profile_dir=profile_dir,
        champion_dir=champion_dir,
        champion_model_file=champion_dir / "approved_model.pkl",
        champion_ref_features_file=champion_dir / "reference_features.parquet",
        champion_ref_predictions_file=champion_dir / "reference_predictions.parquet",
        champion_metadata_file=champion_dir / "model_metadata.json",
        versions_dir=versions_dir,
        version_dir=version_dir,
        version_model_file=(version_dir / "approved_model.pkl") if version_dir else None,
        version_ref_features_file=(
            (version_dir / "reference_features.parquet") if version_dir else None
        ),
        version_ref_predictions_file=(
            (version_dir / "reference_predictions.parquet") if version_dir else None
        ),
        version_metadata_file=(version_dir / "model_metadata.json") if version_dir else None,
    )


def write_latest_run_pointer(
    cfg: dict[str, Any],
    profile_name: str,
    run_ts: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Record the most recent Stage-1 run ID and metadata so downstream runs resolve artifacts."""
    paths = get_run_paths(cfg, profile_name, run_ts)
    paths.latest_pointer_file.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"profile": profile_name, "run_ts": paths.run_ts}
    if extra:
        payload.update(extra)
    paths.latest_pointer_file.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def read_run_pointer(cfg: dict[str, Any], profile_name: str, run_ts: str) -> dict[str, Any]:
    """Read Stage-1 pointer metadata for a profile if present."""
    paths = get_run_paths(cfg, profile_name, run_ts)
    if not paths.latest_pointer_file.exists():
        return {}
    try:
        return json.loads(paths.latest_pointer_file.read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve_effective_run_ts(cfg: dict[str, Any], profile_name: str, run_ts: str) -> str:
    """Return `run_ts` if its Stage-1 Parquet artifacts exist, else fall back to latest run."""
    candidate = get_run_paths(cfg, profile_name, run_ts)
    if candidate.train_features_file.exists() or candidate.inference_features_file.exists():
        return candidate.run_ts
    if candidate.latest_pointer_file.exists():
        pointer = json.loads(candidate.latest_pointer_file.read_text(encoding="utf-8"))
        latest_ts = str(pointer.get("run_ts", "")).strip()
        if latest_ts:
            latest_paths = get_run_paths(cfg, profile_name, latest_ts)
            if latest_paths.train_features_file.exists() or latest_paths.inference_features_file.exists():
                return latest_ts
    return candidate.run_ts


def resolve_mlflow_tracking_uri(raw_uri: str) -> str:
    """Translate Docker host aliases to localhost when executing on the host machine."""
    uri = str(raw_uri or "").strip()
    if not uri:
        uri = "http://host.docker.internal:5001"
    if not Path("/opt/airflow").exists():
        uri = uri.replace("://host.docker.internal", "://localhost")
    return uri


def get_mlflow_config(cfg: dict[str, Any], profile_name: str) -> MLflowConfig:
    """Resolve MLflow tracking URI, experiment name, and registry model name for a profile."""
    mlflow_cfg = cfg.get("mlflow")
    has_section = isinstance(mlflow_cfg, dict)
    section = mlflow_cfg or {}

    # Minimal test configs without an `mlflow` block skip MLflow unless explicitly opted in.
    enabled = bool(section.get("enabled", False)) if not has_section else bool(section.get("enabled", True))
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    raw_uri = env_uri or str(section.get("tracking_uri") or "http://host.docker.internal:5001")
    tracking_uri = resolve_mlflow_tracking_uri(raw_uri)

    exp_prefix = str(section.get("experiment_prefix") or "mlops").strip()
    model_prefix = str(section.get("model_name_prefix") or "attrition").strip()
    strict = bool(section.get("strict", False))
    timeout_sec = int(section.get("request_timeout_sec", 15))

    return MLflowConfig(
        enabled=enabled,
        tracking_uri=tracking_uri,
        experiment_name=f"{exp_prefix}_{profile_name}",
        registered_model_name=f"{model_prefix}_{profile_name}",
        strict=strict,
        request_timeout_sec=timeout_sec,
    )
