"""Artifact extraction, secret redaction, notebook log parsing, and SHAP explainability helpers."""

from __future__ import annotations

import base64
import copy
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SENSITIVE_KEY_RE = re.compile(r"(PASS|SECRET|TOKEN|KEY|URI|CREDENTIAL|AUTH|CONN)", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_id_series(series: pd.Series) -> list[str]:
    """Short-hash identifier values so PII IDs are not leaked in SHAP local explanation artifacts."""
    masked: list[str] = []
    for val in series.tolist():
        digest = hashlib.sha256(str(val).encode("utf-8")).hexdigest()[:12]
        masked.append(f"id_{digest}")
    return masked


def redact_config(obj: Any) -> Any:
    """Recursively redact sensitive configuration keys while keeping structure intact."""
    if isinstance(obj, dict):
        redacted: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str) and not isinstance(v, (dict, list)):
                redacted[key_str] = {"is_set": bool(v), "value": "***REDACTED***"}
            else:
                redacted[key_str] = redact_config(v)
        return redacted
    if isinstance(obj, list):
        return [redact_config(item) for item in obj]
    return copy.deepcopy(obj)


def collect_redacted_env_vars(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Capture environment variables with sensitive values redacted."""
    source = env if env is not None else dict(os.environ)
    result: dict[str, Any] = {}
    for key in sorted(source.keys()):
        val = source[key]
        if _SENSITIVE_KEY_RE.search(key):
            result[key] = {"is_set": bool(val), "value": "***REDACTED***"}
        else:
            result[key] = val
    return result


def collect_runtime_info() -> dict[str, Any]:
    """Collect Python interpreter, OS, and key MLOps package versions."""
    key_pkgs = [
        "apache-airflow",
        "papermill",
        "nbconvert",
        "mlflow",
        "mlflow-skinny",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "pyarrow",
        "shap",
        "matplotlib",
        "sqlalchemy",
    ]
    versions: dict[str, str | None] = {}
    for pkg in key_pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "mplbackend": os.environ.get("MPLBACKEND"),
        "packages": versions,
    }


def write_requirements_snapshot(path: Path) -> Path:
    """Write sorted `package==version` snapshot from the active Python environment."""
    lines = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def snapshot_watch_dirs(dirs: list[str | Path], max_files: int = 5000) -> dict[str, tuple[int, int]]:
    """Record `{resolved_path: (mtime_ns, size)}` for files under `dirs`."""
    snap: dict[str, tuple[int, int]] = {}
    for raw_dir in dirs:
        base = Path(str(raw_dir))
        if not base.exists():
            continue
        for item in base.rglob("*"):
            if len(snap) >= max_files:
                return snap
            try:
                if item.is_file():
                    st = item.stat()
                    snap[str(item.resolve())] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
    return snap


def diff_watch_dirs(
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> list[Path]:
    """Return sorted Paths of files created or modified between `before` and `after` snapshots."""
    changed: list[Path] = []
    for path_str, sig in after.items():
        if path_str not in before or before[path_str] != sig:
            changed.append(Path(path_str))
    return sorted(changed)


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _text_value(raw: Any) -> str:
    if isinstance(raw, list):
        return "".join(str(x) for x in raw)
    return str(raw or "")


def extract_executed_notebook_logs(nb_path: Path) -> tuple[dict[str, Any], str]:
    """Parse an executed `.ipynb` into `(cell_outputs_summary_dict, execution_log_text)`."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells_summary: list[dict[str, Any]] = []
    log_parts: list[str] = []
    error_count = 0

    for idx, cell in enumerate(nb.get("cells") or []):
        cell_type = cell.get("cell_type", "")
        meta = cell.get("metadata") or {}
        pm_meta = meta.get("papermill") or {}
        tags = meta.get("tags") or []
        entry: dict[str, Any] = {
            "cell_index": idx,
            "cell_id": cell.get("id"),
            "cell_type": cell_type,
            "tags": tags,
            "execution_count": cell.get("execution_count"),
            "duration_sec": pm_meta.get("duration"),
            "status": pm_meta.get("status") or ("ok" if cell_type == "code" else "markdown"),
            "output_types": [],
            "mime_types": [],
            "stdout_preview": "",
            "stderr_preview": "",
            "error": None,
        }

        if cell_type == "code":
            log_parts.append(f"=== CELL {idx} (exec={entry['execution_count']}, tags={tags}) ===")
            stdout_buf: list[str] = []
            stderr_buf: list[str] = []
            for out in cell.get("outputs") or []:
                otype = out.get("output_type", "")
                entry["output_types"].append(otype)
                if otype == "stream":
                    txt = _text_value(out.get("text"))
                    if out.get("name") == "stderr":
                        stderr_buf.append(txt)
                    else:
                        stdout_buf.append(txt)
                elif otype in ("execute_result", "display_data"):
                    data = out.get("data") or {}
                    entry["mime_types"].extend(sorted(data.keys()))
                    if "text/plain" in data:
                        stdout_buf.append(_text_value(data["text/plain"]) + "\n")
                elif otype == "error":
                    error_count += 1
                    entry["status"] = "error"
                    tb = _strip_ansi("\n".join(str(line) for line in (out.get("traceback") or [])))
                    entry["error"] = {
                        "ename": out.get("ename"),
                        "evalue": out.get("evalue"),
                        "traceback": tb,
                    }
                    stderr_buf.append(f"{out.get('ename')}: {out.get('evalue')}\n{tb}\n")
            stdout_text = "".join(stdout_buf)
            stderr_text = "".join(stderr_buf)
            entry["stdout_preview"] = stdout_text[:2000]
            entry["stderr_preview"] = stderr_text[:2000]
            if stdout_text.strip():
                log_parts.append(stdout_text.rstrip())
            if stderr_text.strip():
                log_parts.append("[STDERR]\n" + stderr_text.rstrip())

        cells_summary.append(entry)

    summary = {
        "notebook_file": nb_path.name,
        "total_cells": len(cells_summary),
        "code_cells": sum(1 for c in cells_summary if c["cell_type"] == "code"),
        "error_cells": error_count,
        "cells": cells_summary,
    }
    return summary, "\n\n".join(log_parts).strip() + "\n"


def export_notebook_html(nb_path: Path, html_path: Path) -> bool:
    """Export an executed notebook to a self-contained HTML file with embedded images."""
    try:
        import nbformat
        from nbconvert import HTMLExporter

        nb_node = nbformat.read(str(nb_path), as_version=4)
        exporter = HTMLExporter()
        exporter.embed_images = True
        body, _ = exporter.from_notebook_node(nb_node)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(body, encoding="utf-8")
        return True
    except Exception:
        return False


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def extract_model_weights_and_params(pipeline: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract hyperparameters and fitted weights/statistics from an sklearn Pipeline or RF model."""
    params: dict[str, Any] = {}
    fitted: dict[str, Any] = {"pipeline_type": type(pipeline).__name__}

    if hasattr(pipeline, "get_params"):
        raw_params = pipeline.get_params(deep=True)
        params["pipeline_params"] = {
            str(k): (v if isinstance(v, (str, int, float, bool, type(None))) else repr(v))
            for k, v in raw_params.items()
        }

    preprocessor = pipeline.named_steps.get("preprocessor") if hasattr(pipeline, "named_steps") else None
    classifier = pipeline.named_steps.get("classifier") if hasattr(pipeline, "named_steps") else pipeline

    if classifier is not None and hasattr(classifier, "get_params"):
        params["classifier_type"] = type(classifier).__name__
        params["classifier_params"] = {
            str(k): _json_safe(v) for k, v in classifier.get_params(deep=False).items()
        }

    if preprocessor is not None and hasattr(preprocessor, "named_transformers_"):
        pre_info: dict[str, Any] = {}
        for name, trans in preprocessor.named_transformers_.items():
            if trans == "drop" or trans == "passthrough":
                continue
            info: dict[str, Any] = {"type": type(trans).__name__}
            if hasattr(trans, "mean_"):
                info["mean_"] = _json_safe(trans.mean_)
            if hasattr(trans, "scale_"):
                info["scale_"] = _json_safe(trans.scale_)
            if hasattr(trans, "var_"):
                info["var_"] = _json_safe(trans.var_)
            if hasattr(trans, "feature_names_in_"):
                info["feature_names_in_"] = _json_safe(trans.feature_names_in_)
            if hasattr(trans, "categories_"):
                info["categories_"] = _json_safe(trans.categories_)
            pre_info[str(name)] = info
        fitted["preprocessor"] = pre_info

    if classifier is not None:
        clf_info: dict[str, Any] = {"type": type(classifier).__name__}
        for attr in ("classes_", "n_classes_", "n_features_in_", "n_estimators", "n_outputs_"):
            if hasattr(classifier, attr):
                clf_info[attr] = _json_safe(getattr(classifier, attr))
        if hasattr(classifier, "feature_importances_"):
            clf_info["feature_importances_count"] = int(len(classifier.feature_importances_))
        estimators = getattr(classifier, "estimators_", None)
        if estimators:
            depths = [int(est.get_depth()) for est in estimators if hasattr(est, "get_depth")]
            leaves = [int(est.get_n_leaves()) for est in estimators if hasattr(est, "get_n_leaves")]
            nodes = [int(est.tree_.node_count) for est in estimators if hasattr(est, "tree_")]
            clf_info["tree_stats"] = {
                "n_trees": len(estimators),
                "depth_min": min(depths) if depths else 0,
                "depth_max": max(depths) if depths else 0,
                "depth_mean": round(float(np.mean(depths)), 3) if depths else 0.0,
                "leaves_mean": round(float(np.mean(leaves)), 3) if leaves else 0.0,
                "total_nodes": sum(nodes),
                "nodes_mean": round(float(np.mean(nodes)), 3) if nodes else 0.0,
            }
        fitted["classifier"] = clf_info

    return params, fitted


def _group_feature_names(
    raw_names: list[str],
    numeric_features: list[str] | None,
    categorical_features: list[str] | None,
) -> list[str]:
    num_set = set(numeric_features or [])
    cat_sorted = sorted(categorical_features or [], key=len, reverse=True)
    grouped: list[str] = []
    for raw_name in raw_names:
        prefix, rest = raw_name.split("__", 1) if "__" in raw_name else ("", raw_name)
        if prefix == "num" or rest in num_set:
            orig = rest
        else:
            orig = next((c for c in cat_sorted if rest == c or rest.startswith(f"{c}_")), rest)
        grouped.append(orig)
    return grouped


def extract_rf_feature_importance(
    pipeline: Any,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> dict[str, Any] | None:
    """Extract RandomForest Gini importances mapped to both encoded and original feature names."""
    if hasattr(pipeline, "named_steps"):
        classifier = pipeline.named_steps.get("classifier")
        preprocessor = pipeline.named_steps.get("preprocessor")
    else:
        classifier = pipeline
        preprocessor = None

    importances = getattr(classifier, "feature_importances_", None)
    if importances is None:
        return None
    values = [float(v) for v in importances]

    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        raw_names = [str(n) for n in preprocessor.get_feature_names_out()]
    elif hasattr(classifier, "feature_names_in_"):
        raw_names = [str(n) for n in classifier.feature_names_in_]
    else:
        raw_names = [f"feature_{i}" for i in range(len(values))]

    if len(raw_names) != len(values):
        raw_names = [f"feature_{i}" for i in range(len(values))]

    encoded_pairs = sorted(zip(raw_names, values), key=lambda kv: kv[1], reverse=True)
    encoded_features = {name: round(val, 6) for name, val in encoded_pairs}

    grouped_names = _group_feature_names(raw_names, numeric_features, categorical_features)
    grouped_totals: dict[str, float] = {}
    for orig, val in zip(grouped_names, values):
        grouped_totals[orig] = grouped_totals.get(orig, 0.0) + val
    grouped_pairs = sorted(grouped_totals.items(), key=lambda kv: kv[1], reverse=True)
    grouped_by_feature = {name: round(val, 6) for name, val in grouped_pairs}

    return {
        "model_type": type(classifier).__name__,
        "importance_type": "gini_mean_decrease_impurity",
        "grouped_by_feature": grouped_by_feature,
        "encoded_features": encoded_features,
    }


def _normalize_binary_shap_values(raw_shap: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP outputs across SHAP 0.4x (list) and 0.5x (3D ndarray) to positive-class 2D array."""
    if isinstance(raw_shap, list):
        pos_idx = 1 if len(raw_shap) > 1 else 0
        sv = np.asarray(raw_shap[pos_idx], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            pos_idx = 1 if arr.shape[2] > 1 else 0
            sv = arr[:, :, pos_idx]
        else:
            sv = arr

    ev_arr = np.asarray(expected_value, dtype=float).ravel()
    base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    return sv, base_val


def _img_data_uri(png_path: Path) -> str:
    encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def compute_shap_artifacts(
    pipeline: Any,
    X_eval: pd.DataFrame,
    output_dir: Path,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    id_series: pd.Series | None = None,
    max_samples: int = 200,
) -> dict[str, Any]:
    """Compute SHAP TreeExplainer values, tables, PNG plots, and self-contained HTML report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    status_file = output_dir / "shap_status.json"

    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        import shap
    except Exception as exc:
        status = {"status": "skipped", "reason": f"shap/matplotlib unavailable: {exc}"}
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status

    try:
        if hasattr(pipeline, "named_steps"):
            preprocessor = pipeline.named_steps.get("preprocessor")
            classifier = pipeline.named_steps.get("classifier")
        else:
            preprocessor = None
            classifier = pipeline

        if classifier is None:
            raise ValueError("No classifier found for SHAP analysis.")

        if len(X_eval) > max_samples:
            X_sample = X_eval.sample(n=max_samples, random_state=42).reset_index(drop=True)
            sample_ids = (
                id_series.loc[X_eval.sample(n=max_samples, random_state=42).index].reset_index(drop=True)
                if id_series is not None
                else None
            )
        else:
            X_sample = X_eval.reset_index(drop=True)
            sample_ids = id_series.reset_index(drop=True) if id_series is not None else None

        if preprocessor is not None:
            X_enc = preprocessor.transform(X_sample)
            if hasattr(X_enc, "toarray"):
                X_enc = X_enc.toarray()
            X_enc = np.asarray(X_enc, dtype=float)
            raw_names = [str(n) for n in preprocessor.get_feature_names_out()]
        else:
            X_enc = X_sample.to_numpy(dtype=float)
            raw_names = [str(c) for c in X_sample.columns]

        grouped_names = _group_feature_names(raw_names, numeric_features, categorical_features)

        explainer = shap.TreeExplainer(classifier)
        raw_shap = explainer.shap_values(X_enc)
        shap_matrix, base_value = _normalize_binary_shap_values(raw_shap, explainer.expected_value)
        probs = np.asarray(classifier.predict_proba(X_enc)[:, 1], dtype=float)

        additivity_err = float(np.max(np.abs((base_value + shap_matrix.sum(axis=1)) - probs)))

        # Encoded global importance
        enc_mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        enc_df = (
            pd.DataFrame({"encoded_feature": raw_names, "original_feature": grouped_names, "mean_abs_shap": enc_mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        enc_df.to_csv(output_dir / "shap_global_importance_encoded.csv", index=False)

        # Grouped global importance (sum SHAP values per original feature per row before |.|)
        unique_orig = list(dict.fromkeys(grouped_names))
        grouped_shap = np.zeros((shap_matrix.shape[0], len(unique_orig)), dtype=float)
        orig_idx = {name: i for i, name in enumerate(unique_orig)}
        for j, orig in enumerate(grouped_names):
            grouped_shap[:, orig_idx[orig]] += shap_matrix[:, j]
        grouped_mean_abs = np.mean(np.abs(grouped_shap), axis=0)
        grouped_df = (
            pd.DataFrame({"feature": unique_orig, "mean_abs_shap": grouped_mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        grouped_df.to_csv(output_dir / "shap_global_importance.csv", index=False)
        (output_dir / "shap_global_importance.json").write_text(
            json.dumps(
                {
                    "shap_version": getattr(shap, "__version__", "unknown"),
                    "base_value": round(base_value, 6),
                    "samples_evaluated": int(len(X_sample)),
                    "additivity_max_abs_error": round(additivity_err, 8),
                    "grouped_by_feature": {
                        row["feature"]: round(float(row["mean_abs_shap"]), 6)
                        for row in grouped_df.to_dict(orient="records")
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Representative local explanations (hashed IDs)
        order = np.argsort(probs)
        picks = {
            "low_risk": int(order[0]),
            "median_risk": int(order[len(order) // 2]),
            "high_risk": int(order[-1]),
        }
        masked_ids = mask_id_series(sample_ids) if sample_ids is not None else [f"row_{i}" for i in range(len(X_sample))]
        local_records: list[dict[str, Any]] = []
        local_csv_rows: list[dict[str, Any]] = []
        for label, ridx in picks.items():
            contribs = sorted(
                zip(unique_orig, grouped_shap[ridx].tolist()),
                key=lambda kv: abs(kv[1]),
                reverse=True,
            )
            local_records.append(
                {
                    "bucket": label,
                    "masked_id": masked_ids[ridx],
                    "base_value": round(base_value, 6),
                    "predicted_probability": round(float(probs[ridx]), 6),
                    "top_contributions": [{"feature": f, "shap_value": round(v, 6)} for f, v in contribs[:10]],
                }
            )
            for f, v in contribs:
                local_csv_rows.append(
                    {
                        "bucket": label,
                        "masked_id": masked_ids[ridx],
                        "predicted_probability": round(float(probs[ridx]), 6),
                        "feature": f,
                        "shap_value": round(float(v), 6),
                    }
                )
        (output_dir / "shap_local_explanations.json").write_text(json.dumps(local_records, indent=2), encoding="utf-8")
        with (output_dir / "shap_local_explanations.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["bucket", "masked_id", "predicted_probability", "feature", "shap_value"])
            writer.writeheader()
            writer.writerows(local_csv_rows)

        # Plots
        plot_files: list[Path] = []
        bar_path = output_dir / "shap_summary_bar.png"
        fig, ax = plt.subplots(figsize=(8, max(4, min(10, 0.45 * len(grouped_df)))))
        top_g = grouped_df.head(15).iloc[::-1]
        ax.barh(top_g["feature"], top_g["mean_abs_shap"], color="#2563eb")
        ax.set_xlabel("Mean |SHAP value| (grouped by feature)")
        ax.set_title("Global SHAP Feature Importance")
        fig.tight_layout()
        fig.savefig(bar_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        plot_files.append(bar_path)

        beeswarm_path = output_dir / "shap_summary_beeswarm.png"
        fig = plt.figure(figsize=(9, 6))
        shap.summary_plot(shap_matrix, X_enc, feature_names=raw_names, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(beeswarm_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        plot_files.append(beeswarm_path)

        for label, ridx in picks.items():
            wf_path = output_dir / f"shap_waterfall_{label}.png"
            exp_obj = shap.Explanation(
                values=grouped_shap[ridx],
                base_values=base_value,
                data=np.array([X_sample.iloc[ridx][f] if f in X_sample.columns else "" for f in unique_orig], dtype=object),
                feature_names=unique_orig,
            )
            fig = plt.figure(figsize=(8, 5))
            shap.plots.waterfall(exp_obj, max_display=12, show=False)
            plt.title(f"SHAP Waterfall — {label.replace('_', ' ').title()} (p={probs[ridx]:.3f})")
            plt.tight_layout()
            plt.savefig(wf_path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            plot_files.append(wf_path)

        # Self-contained HTML report
        img_sections = "\n".join(
            f'<section><h3>{p.stem.replace("_", " ").title()}</h3><img src="{_img_data_uri(p)}" style="max-width:100%;height:auto;"/></section>'
            for p in plot_files
        )
        html = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>SHAP Explainability Report</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#111}"
            "section{margin:2rem 0;padding:1rem;border:1px solid #e5e7eb;border-radius:8px}</style></head><body>"
            f"<h1>SHAP Explainability Report</h1><p>SHAP v{getattr(shap, '__version__', 'unknown')} | "
            f"Samples: {len(X_sample)} | Base value: {base_value:.4f} | "
            f"Max additivity error: {additivity_err:.2e}</p>{img_sections}</body></html>"
        )
        (output_dir / "shap_report.html").write_text(html, encoding="utf-8")

        status = {
            "status": "ok",
            "shap_version": getattr(shap, "__version__", "unknown"),
            "samples_evaluated": int(len(X_sample)),
            "additivity_max_abs_error": round(additivity_err, 8),
            "files": sorted(p.name for p in output_dir.iterdir() if p.is_file()),
        }
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status
    except Exception as exc:
        status = {"status": "failed", "reason": str(exc)}
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status
