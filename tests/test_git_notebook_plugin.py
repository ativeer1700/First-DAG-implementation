"""Tests for self-contained notebooks, Git notebook loader, artifact helpers, and Airflow listener plugin."""

from __future__ import annotations

import ast
import importlib.util
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
PLUGINS_DIR = PROJECT_ROOT / "plugins"
for p in (SRC_DIR, PLUGINS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ml_pipeline.artifact_helpers import (  # noqa: E402
    collect_redacted_env_vars,
    diff_watch_dirs,
    extract_executed_notebook_logs,
    extract_model_weights_and_params,
    extract_rf_feature_importance,
    mask_id_series,
    redact_config,
    snapshot_watch_dirs,
)
from ml_pipeline.git_notebook_loader import (  # noqa: E402
    fetch_notebook_from_git,
    prepare_temp_notebook_with_preamble,
    sanitize_git_url_for_log,
    validate_git_ref,
    validate_git_url,
)


def _load_plugin_module():
    spec = importlib.util.spec_from_file_location(
        "mlflow_git_notebook_plugin", PLUGINS_DIR / "mlflow_git_notebook_plugin.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_trained_pipeline() -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(11)
    n = 120
    df = pd.DataFrame(
        {
            "EmployeeID": np.arange(1, n + 1),
            "age": rng.integers(24, 58, size=n),
            "tenure": rng.integers(1, 15, size=n),
            "dept": rng.choice(["Sales", "Eng"], size=n),
        }
    )
    y = pd.Series(((df["age"] > 40) | (df["dept"] == "Sales")).astype(int))
    pipe = Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer(
                    transformers=[
                        ("num", StandardScaler(), ["age", "tenure"]),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), ["dept"]),
                    ]
                ),
            ),
            ("classifier", RandomForestClassifier(n_estimators=20, max_depth=5, random_state=42)),
        ]
    )
    pipe.fit(df[["age", "tenure", "dept"]], y)
    return pipe, df[["age", "tenure", "dept"]], df["EmployeeID"]


def _init_git_repo(repo_dir: Path, nb_relpath: str = "notebooks/sample.ipynb") -> tuple[str, Path]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    nb_file = repo_dir / nb_relpath
    nb_file.parent.mkdir(parents=True, exist_ok=True)
    nb_payload = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "p1",
                "metadata": {"tags": ["parameters"]},
                "outputs": [],
                "source": ['config_path = ""\n', 'run_ts = "manual"\n'],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "c1",
                "metadata": {},
                "outputs": [],
                "source": ["print('hello from git notebook')\n"],
            },
        ],
        "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_file.write_text(json.dumps(nb_payload, indent=1) + "\n", encoding="utf-8")
    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "config", "user.name", "Test User"],
        ["git", "add", "."],
        ["git", "commit", "-m", "initial"],
    ):
        subprocess.run(cmd, cwd=str(repo_dir), check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True, text=True).stdout.strip()
    return sha, nb_file


class GitNotebookPluginTests(unittest.TestCase):
    def test_notebooks_are_self_contained(self) -> None:
        expected_params = {
            "01_features.ipynb": {"config_path", "run_ts", "db_profile", "inference_table"},
            "02_train_model.ipynb": {"config_path", "run_ts", "db_profile", "features_run_ts", "gate_report_path"},
            "03_inference.ipynb": {"config_path", "run_ts", "db_profile", "features_run_ts"},
            "04_release_and_monitor.ipynb": {"config_path", "run_ts", "db_profile", "features_run_ts", "drift_report_path"},
        }
        for fname, req_params in expected_params.items():
            nb = json.loads((PROJECT_ROOT / "notebooks" / fname).read_text(encoding="utf-8"))
            found_params: set[str] = set()
            for cell in nb["cells"]:
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(alias.name.startswith("ml_pipeline"), f"{fname} imports {alias.name}")
                            self.assertFalse(alias.name.startswith("mlflow"), f"{fname} imports {alias.name}")
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        self.assertFalse(mod.startswith("ml_pipeline"), f"{fname} imports from {mod}")
                        self.assertFalse(mod.startswith("mlflow"), f"{fname} imports from {mod}")
                if "parameters" in (cell.get("metadata") or {}).get("tags", []):
                    for node in tree.body:
                        if isinstance(node, ast.Assign):
                            for tgt in node.targets:
                                if isinstance(tgt, ast.Name):
                                    found_params.add(tgt.id)
            self.assertTrue(req_params.issubset(found_params), f"{fname} missing params: {req_params - found_params}")

    def test_git_url_ref_validation_and_redaction(self) -> None:
        self.assertEqual(
            validate_git_url("https://github.com/ativeer1700/First-DAG-implementation.git"),
            "https://github.com/ativeer1700/First-DAG-implementation.git",
        )
        self.assertEqual(
            sanitize_git_url_for_log("https://user:secret_tok@github.com/org/repo.git"),
            "https://github.com/org/repo.git",
        )
        for bad_url in ("--upload-pack=evil", "ftp://example.com/r.git", "https://bad url.com"):
            with self.assertRaises(ValueError):
                validate_git_url(bad_url)
        for bad_ref in ("-bad", "main..other", "refs/heads/a b", "bad.lock"):
            with self.assertRaises(ValueError):
                validate_git_ref(bad_ref)

        red_env = collect_redacted_env_vars({"SAFE_VAR": "ok", "ML_PG_PASSWORD": "pw", "GIT_TOKEN": "tok", "MLFLOW_TRACKING_URI": "http://x"})
        self.assertEqual(red_env["SAFE_VAR"], "ok")
        self.assertEqual(red_env["ML_PG_PASSWORD"]["value"], "***REDACTED***")
        self.assertTrue(red_env["GIT_TOKEN"]["is_set"])
        self.assertEqual(red_env["MLFLOW_TRACKING_URI"]["value"], "***REDACTED***")

        red_cfg = redact_config({"mlflow": {"tracking_uri": "http://host:5001", "enabled": True}, "db": {"password_env": "ML_PG_PASSWORD"}})
        self.assertEqual(red_cfg["mlflow"]["tracking_uri"]["value"], "***REDACTED***")
        self.assertTrue(red_cfg["mlflow"]["enabled"])
        self.assertEqual(red_cfg["db"]["password_env"]["value"], "***REDACTED***")

    def test_fetch_notebook_from_local_git_repo_and_preamble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            repo_dir = tmp_dir / "origin_repo"
            sha, _ = _init_git_repo(repo_dir, "notebooks/01_features.ipynb")
            git_cfg = {"repo_url": str(repo_dir), "ref": "main", "subdir": "notebooks"}

            fetched, prov = fetch_notebook_from_git("01_features.ipynb", git_cfg, tmp_dir / "w1", allow_local_git=True)
            self.assertEqual(prov["commit_sha"], sha)
            self.assertEqual(len(prov["notebook_sha256"]), 64)
            original_text = fetched.read_text(encoding="utf-8")

            # Fetch by exact commit SHA
            git_cfg_sha = {**git_cfg, "ref": sha}
            fetched_sha, prov_sha = fetch_notebook_from_git("01_features.ipynb", git_cfg_sha, tmp_dir / "w2", allow_local_git=True)
            self.assertEqual(prov_sha["commit_sha"], sha)
            self.assertEqual(fetched_sha.read_text(encoding="utf-8"), original_text)

            # Preamble injection must NOT modify the cloned source notebook
            wrapped = prepare_temp_notebook_with_preamble(
                fetched, tmp_dir / "wrapped.ipynb", tracking_uri="http://localhost:5001", run_id="run123", enable_autolog=True
            )
            self.assertEqual(fetched.read_text(encoding="utf-8"), original_text)
            wrapped_nb = json.loads(wrapped.read_text(encoding="utf-8"))
            self.assertIn("mlflow_plugin_preamble", wrapped_nb["cells"][1]["metadata"]["tags"])
            preamble_src = "".join(wrapped_nb["cells"][1]["source"])
            self.assertIn("MLFLOW_RUN_ID", preamble_src)
            self.assertIn("autolog(", preamble_src)

    def test_watch_dir_diff_and_executed_notebook_log_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            d = tmp_dir / "watch"
            d.mkdir()
            (d / "old.txt").write_text("v1", encoding="utf-8")
            before = snapshot_watch_dirs([d])
            (d / "new.txt").write_text("v2", encoding="utf-8")
            (d / "old.txt").write_text("v1-updated", encoding="utf-8")
            after = snapshot_watch_dirs([d])
            changed = {p.name for p in diff_watch_dirs(before, after)}
            self.assertEqual(changed, {"new.txt", "old.txt"})

            exec_nb = tmp_dir / "exec.ipynb"
            exec_nb.write_text(
                json.dumps(
                    {
                        "cells": [
                            {
                                "cell_type": "code",
                                "id": "c0",
                                "execution_count": 1,
                                "metadata": {"papermill": {"duration": 0.42, "status": "completed"}},
                                "outputs": [
                                    {"output_type": "stream", "name": "stdout", "text": ["line1\n"]},
                                    {"output_type": "error", "ename": "ValueError", "evalue": "boom", "traceback": ["Traceback...", "ValueError: boom"]},
                                ],
                            }
                        ],
                        "metadata": {},
                        "nbformat": 4,
                        "nbformat_minor": 5,
                    }
                ),
                encoding="utf-8",
            )
            summary, log_txt = extract_executed_notebook_logs(exec_nb)
            self.assertEqual(summary["error_cells"], 1)
            self.assertIn("line1", log_txt)
            self.assertIn("ValueError: boom", log_txt)

    def test_model_weights_params_feature_importance_and_id_masking(self) -> None:
        pipe, _, ids = _make_trained_pipeline()
        params_d, fitted_d = extract_model_weights_and_params(pipe)
        self.assertEqual(params_d["classifier_type"], "RandomForestClassifier")
        self.assertIn("mean_", fitted_d["preprocessor"]["num"])
        self.assertIn("categories_", fitted_d["preprocessor"]["cat"])
        self.assertEqual(fitted_d["classifier"]["n_estimators"], 20)
        self.assertEqual(fitted_d["classifier"]["tree_stats"]["n_trees"], 20)

        fi = extract_rf_feature_importance(pipe, numeric_features=["age", "tenure"], categorical_features=["dept"])
        self.assertIsNotNone(fi)
        assert fi is not None
        self.assertAlmostEqual(sum(fi["grouped_by_feature"].values()), 1.0, places=4)

        masked = mask_id_series(ids.head(3))
        self.assertTrue(all(m.startswith("id_") and len(m) == 15 for m in masked))

    def test_plugin_lifecycle_running_to_success_and_failed(self) -> None:
        plugin_mod = _load_plugin_module()
        listener = plugin_mod.MLflowGitNotebookListener()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            repo_dir = tmp_dir / "repo"
            sha, _ = _init_git_repo(repo_dir, "notebooks/02_train_model.ipynb")

            runs_dir = tmp_dir / "runs"
            models_dir = tmp_dir / "models"
            outputs_dir = tmp_dir / "outputs"
            for d in (runs_dir, models_dir, outputs_dir):
                d.mkdir(parents=True, exist_ok=True)

            mlflow_db = tmp_dir / "mlflow.db"
            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "test_prof",
                            "profiles": {
                                "test_prof": {
                                    "dialect": "sqlite",
                                    "database": str(tmp_dir / "app.sqlite"),
                                    "tables": {"raw_table": "raw", "predictions_table": "preds", "monitoring_table": "mon"},
                                    "preprocessing": {
                                        "id_column": "EmployeeID",
                                        "target_column": "target",
                                        "numeric_features": ["age", "tenure"],
                                        "categorical_features": ["dept"],
                                    },
                                    "model": {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 1, "gate_metric": "f1_score", "min_gate_score": 0.6},
                                }
                            },
                        },
                        "mlflow": {
                            "enabled": True,
                            "tracking_uri": f"sqlite:///{mlflow_db}",
                            "experiment_prefix": "testexp",
                            "model_name_prefix": "testmdl",
                            "strict": True,
                        },
                        "paths": {
                            "runs_dir": str(runs_dir),
                            "models_dir": str(models_dir),
                            "outputs_dir": str(outputs_dir),
                        },
                        "git_notebooks": {
                            "enabled": True,
                            "allow_local_git": True,
                            "repo_url": str(repo_dir),
                            "ref": "main",
                            "subdir": "notebooks",
                            "fallback_to_local": False,
                            "inject_mlflow_preamble": True,
                            "enable_mlflow_autolog": True,
                            "watch_dirs": [str(runs_dir), str(models_dir), str(outputs_dir)],
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Create fake PapermillOperator type name
            PapermillOperator = type("PapermillOperator", (), {})
            gate_report_path = outputs_dir / "gate_r1.json"
            out_nb = outputs_dir / "02_train_out.ipynb"
            task = PapermillOperator()
            task.input_nb = "/opt/airflow/notebooks/02_train_model.ipynb"
            task.output_nb = str(out_nb)
            task.parameters = {
                "config_path": str(cfg_file),
                "run_ts": "r1",
                "db_profile": "test_prof",
                "features_run_ts": "r1",
                "gate_report_path": str(gate_report_path),
            }
            ti = SimpleNamespace(dag_id="00_full_pipeline_dag", task_id="train_and_evaluate", run_id="r1", try_number=1, task=task)

            listener.on_task_instance_running(None, ti)
            self.assertTrue(Path(task.input_nb).name.startswith("wrapped_"))

            # Simulate notebook execution writing model, reference files, metadata, gate report, and output notebook
            pipe, X_df, _ = _make_trained_pipeline()
            vdir = models_dir / "test_prof" / "versions" / "r1"
            vdir.mkdir(parents=True, exist_ok=True)
            vmodel = vdir / "approved_model.pkl"
            with vmodel.open("wb") as fh:
                pickle.dump(pipe, fh)
            vref = vdir / "reference_features.parquet"
            X_df.to_parquet(vref, index=False)
            vref_p = vdir / "reference_predictions.parquet"
            pd.DataFrame({"termination_probability": pipe.predict_proba(X_df)[:, 1]}).to_parquet(vref_p, index=False)
            vmeta = vdir / "model_metadata.json"
            vmeta.write_text(json.dumps({"model_version": "r1", "metrics": {"accuracy": 0.95, "f1_score": 0.95, "roc_auc": 0.98}}), encoding="utf-8")
            gate_report_path.write_text(
                json.dumps(
                    {
                        "profile": "test_prof",
                        "run_ts": "r1",
                        "version_model_file": str(vmodel),
                        "champion_model_file": str(models_dir / "test_prof" / "champion" / "approved_model.pkl"),
                        "version_ref_features_file": str(vref),
                        "version_ref_predictions_file": str(vref_p),
                        "version_metadata_file": str(vmeta),
                        "passed_gate": True,
                        "beats_or_matches_champion": True,
                        "promoted": True,
                        "champion_available": True,
                        "gate_metric": "f1_score",
                        "min_gate_score": 0.6,
                        "metrics": {"accuracy": 0.95, "f1_score": 0.95, "roc_auc": 0.98},
                        "champion_metrics": None,
                        "train_rows": 96,
                        "test_rows": 24,
                    }
                ),
                encoding="utf-8",
            )
            out_nb.write_text(
                json.dumps(
                    {
                        "cells": [{"cell_type": "code", "id": "c1", "execution_count": 1, "metadata": {}, "outputs": [{"output_type": "stream", "name": "stdout", "text": ["trained ok\n"]}]}],
                        "metadata": {},
                        "nbformat": 4,
                        "nbformat_minor": 5,
                    }
                ),
                encoding="utf-8",
            )

            listener.on_task_instance_success(None, ti)

            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
            exp = client.get_experiment_by_name("testexp_test_prof")
            self.assertIsNotNone(exp)
            runs = client.search_runs(experiment_ids=[exp.experiment_id], filter_string="tags.pipeline_stage = '02_train_champion_challenger'")
            self.assertEqual(len(runs), 1)
            run_id = runs[0].info.run_id
            top_artifacts = {item.path for item in client.list_artifacts(run_id)}
            for folder in (
                "inputs",
                "notebooks",
                "logs",
                "outputs",
                "pickle_model",
                "model_weights_and_params",
                "model_metadata",
                "feature_importance",
                "shap",
                "environment",
                "reference_baseline",
                "champion_challenger",
            ):
                self.assertIn(folder, top_artifacts, f"Missing artifact folder: {folder} (got {top_artifacts})")

            # Verify Model Registry @champion alias was synced by plugin!
            champ_mv = client.get_model_version_by_alias("testmdl_test_prof", "champion")
            self.assertEqual(str(champ_mv.version), "1")
            self.assertEqual(runs[0].data.tags.get("git_commit_sha"), sha)

            # Failure path
            task2 = PapermillOperator()
            task2.input_nb = "/opt/airflow/notebooks/02_train_model.ipynb"
            task2.output_nb = str(outputs_dir / "02_fail.ipynb")
            task2.parameters = {"config_path": str(cfg_file), "run_ts": "r2", "db_profile": "test_prof", "features_run_ts": "r2"}
            ti2 = SimpleNamespace(dag_id="00_full_pipeline_dag", task_id="train_and_evaluate", run_id="r2", try_number=1, task=task2)
            listener.on_task_instance_running(None, ti2)
            listener.on_task_instance_failed(None, ti2, RuntimeError("notebook boom"))
            fail_runs = client.search_runs(experiment_ids=[exp.experiment_id], filter_string="tags.stage_run_ts = 'r2'")
            self.assertEqual(len(fail_runs), 1)
            self.assertEqual(fail_runs[0].info.status, "FAILED")
            self.assertIn("logs", {item.path for item in client.list_artifacts(fail_runs[0].info.run_id)})


if __name__ == "__main__":
    unittest.main()
