"""Secure Git/GitHub notebook fetcher and temporary MLflow preamble injector."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_SAFE_SCHEME_PREFIXES = ("https://", "http://", "ssh://")
_SCP_GIT_RE = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:[A-Za-z0-9._/~-]+(?:\.git)?$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_BAD_REF_RE = re.compile(r"[\x00-\x1f\x7f\s~^:?*\[\\]")


def sanitize_git_url_for_log(url: str) -> str:
    """Strip accidental userinfo (username/token/password) before logging or saving provenance."""
    raw = str(url or "").strip()
    if not raw.startswith(_SAFE_SCHEME_PREFIXES):
        return raw
    parts = urlsplit(raw)
    if parts.username or parts.password:
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))
    return raw


def validate_git_url(url: str, allow_local_git: bool = False) -> str:
    """Validate a Git repository URL (or local path when explicitly allowed for tests)."""
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("git_notebooks.repo_url must not be empty.")
    if raw.startswith("-"):
        raise ValueError(f"Unsafe git repo_url (leading dash): '{raw}'")
    if any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise ValueError(f"Unsafe git repo_url (contains whitespace/control chars): '{sanitize_git_url_for_log(raw)}'")

    if raw.startswith(_SAFE_SCHEME_PREFIXES) or _SCP_GIT_RE.match(raw):
        return raw

    if allow_local_git:
        if raw.startswith("file://"):
            return raw
        candidate = Path(raw)
        if candidate.exists():
            return str(candidate.resolve())

    raise ValueError(
        f"Unsupported git repo_url scheme: '{sanitize_git_url_for_log(raw)}'. "
        "Use https://, http://, ssh://, or git@host:org/repo.git."
    )


def validate_git_ref(ref: str) -> str:
    """Validate a Git branch, tag, or commit SHA."""
    raw = str(ref or "").strip()
    if not raw:
        raise ValueError("git_notebooks.ref must not be empty.")
    if (
        raw.startswith("-")
        or raw.startswith("/")
        or raw.endswith("/")
        or raw.endswith(".")
        or raw.endswith(".lock")
        or ".." in raw
        or "@{" in raw
        or _BAD_REF_RE.search(raw)
    ):
        raise ValueError(f"Unsafe git ref: '{raw}'")
    return raw


def _safe_join_under(base: Path, *parts: str) -> Path:
    """Join relative path segments under `base` and block traversal outside `base`."""
    base_resolved = base.resolve()
    cleaned_parts = []
    for part in parts:
        p = str(part or "").strip().strip("/")
        if not p:
            continue
        if "\\" in p or "\x00" in p:
            raise ValueError(f"Unsafe notebook path segment: '{part}'")
        cleaned_parts.append(p)
    target = base_resolved.joinpath(*cleaned_parts).resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise ValueError(f"Path traversal blocked: '{target}' escapes '{base_resolved}'")
    return target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_git_token(git_conn_id: str) -> tuple[str, str] | None:
    """Look up Git credentials from Airflow Connection or GIT_TOKEN env var."""
    conn_id = str(git_conn_id or "").strip()
    if conn_id:
        try:
            from airflow.hooks.base import BaseHook

            conn = BaseHook.get_connection(conn_id)
            token = (conn.password or "").strip()
            user = (conn.login or "x-access-token").strip()
            if token:
                return user, token
        except Exception:
            pass
    env_token = os.environ.get("GIT_TOKEN", "").strip()
    if env_token:
        return os.environ.get("GIT_USERNAME", "x-access-token").strip() or "x-access-token", env_token
    return None


def _run_git(
    args: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
        check=False,
    )


def resolve_notebook_git_spec(notebook_name: str, git_cfg: dict[str, Any]) -> dict[str, str]:
    """Resolve repo_url, ref, relpath, and git_conn_id for a notebook name."""
    nb_map = git_cfg.get("notebook_map") or {}
    override = nb_map.get(notebook_name) or {}
    repo_url = str(override.get("repo_url") or git_cfg.get("repo_url") or "").strip()
    ref = str(override.get("ref") or git_cfg.get("ref") or "main").strip()
    git_conn_id = str(override.get("git_conn_id") or git_cfg.get("git_conn_id") or "").strip()
    if override.get("path"):
        relpath = str(override["path"]).strip().lstrip("/")
    else:
        subdir = str(git_cfg.get("subdir") or "").strip().strip("/")
        relpath = f"{subdir}/{notebook_name}" if subdir else notebook_name
    return {
        "repo_url": repo_url,
        "ref": ref,
        "relpath": relpath,
        "git_conn_id": git_conn_id,
    }


def fetch_notebook_from_git(
    notebook_name: str,
    git_cfg: dict[str, Any],
    work_dir: Path,
    allow_local_git: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Shallow-fetch `notebook_name` from Git/GitHub and return (path, provenance_dict)."""
    spec = resolve_notebook_git_spec(notebook_name, git_cfg)
    repo_url = validate_git_url(spec["repo_url"], allow_local_git=allow_local_git)
    ref = validate_git_ref(spec["ref"])
    relpath = spec["relpath"]

    work_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = work_dir / "repo"
    sanitized_url = sanitize_git_url_for_log(repo_url)

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    askpass_dir: tempfile.TemporaryDirectory[str] | None = None
    creds = _resolve_git_token(spec["git_conn_id"])
    if creds is not None:
        user, token = creds
        askpass_dir = tempfile.TemporaryDirectory(prefix="git_askpass_")
        askpass_path = Path(askpass_dir.name) / "askpass.sh"
        askpass_path.write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            '  *Username*) printf "%s\\n" "$MLOPS_GIT_USERNAME" ;;\n'
            '  *) printf "%s\\n" "$MLOPS_GIT_TOKEN" ;;\n'
            "esac\n",
            encoding="utf-8",
        )
        askpass_path.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        env["GIT_ASKPASS"] = str(askpass_path)
        env["MLOPS_GIT_USERNAME"] = user
        env["MLOPS_GIT_TOKEN"] = token

    try:
        cloned = False
        if not _SHA_RE.match(ref):
            res = _run_git(
                ["clone", "--depth", "1", "--branch", ref, "--single-branch", repo_url, str(repo_dir)],
                env=env,
            )
            cloned = res.returncode == 0
            if not cloned:
                # Fallback for detached tags or servers rejecting --branch on certain refs.
                if repo_dir.exists():
                    import shutil

                    shutil.rmtree(repo_dir, ignore_errors=True)

        if not cloned:
            res_init = _run_git(["clone", "--no-checkout", "--filter=blob:none", repo_url, str(repo_dir)], env=env)
            if res_init.returncode != 0:
                res_init = _run_git(["clone", "--no-checkout", repo_url, str(repo_dir)], env=env)
            if res_init.returncode != 0:
                err_msg = (res_init.stderr or res_init.stdout).replace(
                    env.get("MLOPS_GIT_TOKEN", "__NO_TOKEN__"), "***REDACTED***"
                )
                raise RuntimeError(f"git clone failed for '{sanitized_url}': {err_msg.strip()}")
            res_fetch = _run_git(["fetch", "--depth", "1", "origin", ref], cwd=repo_dir, env=env)
            if res_fetch.returncode != 0:
                res_fetch = _run_git(["fetch", "origin", ref], cwd=repo_dir, env=env)
            if res_fetch.returncode != 0:
                err_msg = (res_fetch.stderr or res_fetch.stdout).replace(
                    env.get("MLOPS_GIT_TOKEN", "__NO_TOKEN__"), "***REDACTED***"
                )
                raise RuntimeError(f"git fetch failed for ref '{ref}': {err_msg.strip()}")
            res_co = _run_git(["checkout", "--detach", "FETCH_HEAD"], cwd=repo_dir, env=env)
            if res_co.returncode != 0:
                err_msg = (res_co.stderr or res_co.stdout).strip()
                raise RuntimeError(f"git checkout failed for ref '{ref}': {err_msg}")

        sha_res = _run_git(["rev-parse", "HEAD"], cwd=repo_dir, env=env)
        if sha_res.returncode != 0:
            raise RuntimeError(f"git rev-parse HEAD failed: {sha_res.stderr.strip()}")
        commit_sha = sha_res.stdout.strip()

        nb_path = _safe_join_under(repo_dir, relpath)
        if not nb_path.is_file():
            raise FileNotFoundError(
                f"Notebook '{relpath}' not found in '{sanitized_url}' at commit '{commit_sha}'."
            )

        provenance = {
            "source": "git",
            "repo_url": sanitized_url,
            "ref": ref,
            "commit_sha": commit_sha,
            "notebook_name": notebook_name,
            "notebook_relpath": relpath,
            "notebook_sha256": _sha256_file(nb_path),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        return nb_path, provenance
    finally:
        if askpass_dir is not None:
            askpass_dir.cleanup()


def prepare_temp_notebook_with_preamble(
    src_nb: Path,
    dst_nb: Path,
    tracking_uri: str,
    run_id: str,
    enable_autolog: bool = True,
) -> Path:
    """Write a temp copy of `src_nb` with an ephemeral MLflow binding + optional autolog cell."""
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    cells = list(nb.get("cells") or [])

    preamble_lines = [
        "# Ephemeral MLflow binding cell injected by Airflow listener plugin (Git source untouched)\n",
        "import os as _mlf_os\n",
        f"_mlf_os.environ['MLFLOW_TRACKING_URI'] = {tracking_uri!r}\n",
        f"_mlf_os.environ['MLFLOW_RUN_ID'] = {run_id!r}\n",
        "_mlf_os.environ.setdefault('MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING', 'false')\n",
    ]
    if enable_autolog:
        preamble_lines.extend(
            [
                "try:\n",
                "    import mlflow as _mlf\n",
                f"    _mlf.set_tracking_uri({tracking_uri!r})\n",
                "    _mlf.autolog(\n",
                "        log_models=True,\n",
                "        log_input_examples=True,\n",
                "        log_model_signatures=True,\n",
                "        silent=True,\n",
                "    )\n",
                "except Exception as _mlf_exc:\n",
                "    print(f'[mlflow-plugin] NOTE: autolog skipped: {_mlf_exc}')\n",
            ]
        )

    preamble_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "mlflow-plugin-preamble",
        "metadata": {"tags": ["mlflow_plugin_preamble"]},
        "outputs": [],
        "source": preamble_lines,
    }

    # Insert right after the `parameters` cell so Papermill parameter injection stays intact.
    insert_at = 0
    for idx, cell in enumerate(cells):
        tags = (cell.get("metadata") or {}).get("tags") or []
        if "parameters" in tags:
            insert_at = idx + 1
            break
    cells.insert(insert_at, preamble_cell)
    nb["cells"] = cells

    dst_nb.parent.mkdir(parents=True, exist_ok=True)
    dst_nb.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return dst_nb
