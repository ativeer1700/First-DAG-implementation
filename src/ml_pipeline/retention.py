"""Artifact retention cleanup so long-running deployments do not exhaust disk space."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from ml_pipeline.config import load_config, resolve_path


def _prune_old_entries(entries: list[Path], keep: int) -> int:
    if keep < 1 or len(entries) <= keep:
        return 0
    sorted_entries = sorted(entries, key=lambda p: p.stat().st_mtime, reverse=True)
    removed = 0
    for stale in sorted_entries[keep:]:
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        else:
            stale.unlink(missing_ok=True)
        removed += 1
    return removed


def cleanup_old_artifacts(
    config_path: str | Path = "/opt/airflow/config/config.yaml",
    db_profile: str | None = None,
) -> dict[str, Any]:
    """Prune stale run directories and old output notebooks beyond retention.max_runs_to_keep."""
    cfg, profile_name, _ = load_config(config_path, db_profile=db_profile)
    paths_cfg = cfg.get("paths") or {}
    retention_cfg = cfg.get("retention") or {}
    keep = int(retention_cfg.get("max_runs_to_keep", 20))

    runs_profile_dir = resolve_path(paths_cfg.get("runs_dir", "/opt/airflow/data/runs")) / profile_name
    run_dirs = [
        p for p in runs_profile_dir.iterdir() if p.is_dir()
    ] if runs_profile_dir.exists() else []
    removed_runs = _prune_old_entries(run_dirs, keep=keep)

    outputs_dir = resolve_path(paths_cfg.get("outputs_dir", "/opt/airflow/outputs"))
    output_files = [
        p
        for p in outputs_dir.iterdir()
        if p.is_file() and p.suffix in {".ipynb", ".json"} and not p.name.startswith("test_")
    ] if outputs_dir.exists() else []
    # Keep up to 4 files per logical run (features, train, inference, release + jsons)
    removed_outputs = _prune_old_entries(output_files, keep=keep * 6)

    print(
        f"[retention] profile={profile_name} | keep={keep} | "
        f"removed_run_dirs={removed_runs} | removed_outputs={removed_outputs}"
    )
    return {
        "profile": profile_name,
        "keep": keep,
        "removed_run_dirs": removed_runs,
        "removed_outputs": removed_outputs,
    }
