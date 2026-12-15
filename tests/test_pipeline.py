"""Unit and integration tests for the multi-database continuous ML pipeline and Airflow DAGs."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ml_pipeline.config import load_config  # noqa: E402
from ml_pipeline.db import SourceTableError, bootstrap_and_preflight, get_engine, validate_identifier  # noqa: E402
from ml_pipeline.drift import (  # noqa: E402
    calculate_psi,
    evaluate_categorical_drift,
    evaluate_numeric_drift,
    evaluate_prediction_drift,
    release_and_monitor,
)
from ml_pipeline.features import run_feature_engineering  # noqa: E402
from ml_pipeline.inference import run_batch_inference  # noqa: E402
from ml_pipeline.retention import cleanup_old_artifacts  # noqa: E402
from ml_pipeline.train import run_training_and_gate  # noqa: E402


def _populate_raw_table(db_file: Path, df: pd.DataFrame, table_name: str = "raw_hr") -> None:
    eng, _ = get_engine({"dialect": "sqlite", "database": str(db_file)})
    try:
        df.to_sql(table_name, eng, if_exists="replace", index=False)
    finally:
        eng.dispose()


def _make_synthetic_df(n_rows: int = 160, shift: float = 0.0, dept_shift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    ages = rng.integers(24, 58, size=n_rows) + shift
    tenure = rng.integers(1, 15, size=n_rows) + (shift / 2.0)
    depts = rng.choice(["Sales", "R&D"], size=n_rows, p=[0.1, 0.9] if dept_shift else [0.5, 0.5])
    # Deterministic signal so RF learns easily and reliably clears F1/AUC gates
    risk_score = (ages > 42).astype(int) + (depts == "Sales").astype(int)
    targets = np.where(risk_score >= 1, "Yes", "No")
    return pd.DataFrame(
        {
            "EmployeeNumber": np.arange(1, n_rows + 1),
            "Age": ages,
            "YearsAtCompany": tenure,
            "Department": depts,
            "OverTime": np.where(risk_score >= 1, "Yes", "No"),
            "Attrition": targets,
        }
    )


class PipelineTests(unittest.TestCase):
    def test_load_real_config_profiles(self) -> None:
        cfg_path = PROJECT_ROOT / "config" / "config.yaml"
        _, active, _ = load_config(cfg_path)
        self.assertIn(active, {"mfg_postgres", "ibm_hr_postgres"})

        _, mfg_name, mfg_cfg = load_config(cfg_path, db_profile="mfg_postgres")
        self.assertEqual(mfg_name, "mfg_postgres")
        self.assertEqual(mfg_cfg["database"], "mldb")

        _, switched, ibm_cfg = load_config(cfg_path, db_profile="ibm_hr_postgres")
        self.assertEqual(switched, "ibm_hr_postgres")
        self.assertEqual(ibm_cfg["database"], "ibm_mldb")

        with self.assertRaises(KeyError):
            load_config(cfg_path, db_profile="nonexistent_db")

    def test_identifier_validation_blocks_sql_injection(self) -> None:
        self.assertEqual(validate_identifier("ml_predictions"), "ml_predictions")
        with self.assertRaises(ValueError):
            validate_identifier("ml_predictions; DROP TABLE users;--")

    def test_preflight_requires_populated_source_table_and_never_loads_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_file = tmp_dir / "prod.sqlite"
            stray_csv = tmp_dir / "should_never_load.csv"
            _make_synthetic_df(n_rows=100).to_csv(stray_csv, index=False)

            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "prod_db",
                            "profiles": {
                                "prod_db": {
                                    "dialect": "sqlite",
                                    "database": str(db_file),
                                    # Even if legacy auto_seed keys appear, preflight must ignore them.
                                    "auto_seed": True,
                                    "seed_csv": str(stray_csv),
                                    "tables": {
                                        "raw_table": "raw_hr",
                                        "predictions_table": "ml_predictions",
                                        "monitoring_table": "drift_monitoring_logs",
                                    },
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            # 1. Missing source table raises SourceTableError and never loads CSV
            with self.assertRaises(SourceTableError) as missing_ctx:
                bootstrap_and_preflight(cfg_file)
            self.assertIn("missing", str(missing_ctx.exception).lower())

            # 2. Empty source table (0 rows) raises SourceTableError
            empty_df = _make_synthetic_df(n_rows=10).iloc[0:0]
            _populate_raw_table(db_file, empty_df)
            with self.assertRaises(SourceTableError) as empty_ctx:
                bootstrap_and_preflight(cfg_file)
            self.assertIn("empty", str(empty_ctx.exception).lower())

            # 3. Populated source table succeeds and creates output tables
            _populate_raw_table(db_file, _make_synthetic_df(n_rows=80))
            pre = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre["raw_rows"], 80)
            self.assertNotIn("auto_seeded", pre)

    def test_end_to_end_sqlite_multi_profile_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_a = tmp_dir / "db_a.sqlite"
            db_b = tmp_dir / "db_b.sqlite"
            _populate_raw_table(db_a, _make_synthetic_df(n_rows=180, shift=0.0))
            _populate_raw_table(db_b, _make_synthetic_df(n_rows=180, shift=2.0))

            cfg_file = tmp_dir / "config.yaml"

            def _profile(db_file: Path) -> dict:
                return {
                    "dialect": "sqlite",
                    "database": str(db_file),
                    "tables": {
                        "raw_table": "raw_hr",
                        "predictions_table": "ml_predictions",
                        "monitoring_table": "drift_monitoring_logs",
                    },
                    "preprocessing": {
                        "id_column": "EmployeeNumber",
                        "target_column": "Attrition",
                        "positive_label": "Yes",
                        "negative_label": "No",
                        "snapshot_date_column": None,
                        "derived_features": [
                            {"name": "HireAge", "op": "subtract", "left": "Age", "right": "YearsAtCompany"}
                        ],
                        "numeric_features": ["Age", "YearsAtCompany", "HireAge"],
                        "categorical_features": ["Department", "OverTime"],
                        "min_rows": 50,
                        "max_null_ratio": 0.4,
                    },
                    "model": {
                        "n_estimators": 40,
                        "max_depth": 6,
                        "min_samples_leaf": 2,
                        "gate_metric": "f1_score",
                        "min_gate_score": 0.65,
                        "champion_regression_tolerance": 0.02,
                    },
                    "drift": {
                        "ks_stat_threshold": 0.15,
                        "p_value_threshold": 0.05,
                        "psi_threshold": 0.25,
                        "js_distance_threshold": 0.15,
                        "unseen_category_threshold": 0.05,
                        "prediction_ks_threshold": 0.15,
                        "min_drifted_features_to_retrain": 1,
                    },
                }

            cfg_data = {
                "database": {
                    "active": "profile_a",
                    "profiles": {
                        "profile_a": _profile(db_a),
                        "profile_b": _profile(db_b),
                    },
                },
                "paths": {
                    "runs_dir": str(tmp_dir / "runs"),
                    "models_dir": str(tmp_dir / "models"),
                    "outputs_dir": str(tmp_dir / "outputs"),
                },
                "retention": {"max_runs_to_keep": 1},
            }
            cfg_file.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

            # Run profile_a end-to-end
            pre = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre["raw_rows"], 180)

            feat = run_feature_engineering(cfg_file, run_ts="run_1")
            self.assertEqual(feat["rows"], 180)

            gate = run_training_and_gate(cfg_file, run_ts="run_1")
            self.assertTrue(gate["passed_gate"])
            self.assertTrue(gate["promoted"])

            inf = run_batch_inference(cfg_file, run_ts="run_1")
            self.assertEqual(inf["rows"], 180)

            drift_res = release_and_monitor(cfg_file, run_ts="run_1")
            self.assertFalse(drift_res["drift_detected"])

            # Retry same run_ts: predictions must remain idempotent (180 rows, not 360)
            release_and_monitor(cfg_file, run_ts="run_1")
            _, _, prof_a_cfg = load_config(cfg_file)
            eng_a, _ = get_engine(prof_a_cfg)
            with eng_a.connect() as conn:
                pred_cnt = conn.execute(text("SELECT COUNT(*) FROM ml_predictions")).scalar_one()
                mon_cnt = conn.execute(text("SELECT COUNT(*) FROM drift_monitoring_logs")).scalar_one()
            eng_a.dispose()
            self.assertEqual(pred_cnt, 180)
            self.assertEqual(mon_cnt, 2)

            # Switch active profile in config.yaml -> profile_b uses isolated DB and model store
            cfg_data["database"]["active"] = "profile_b"
            cfg_file.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
            pre_b = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre_b["active_profile"], "profile_b")
            run_feature_engineering(cfg_file, run_ts="run_b1")
            gate_b = run_training_and_gate(cfg_file, run_ts="run_b1")
            self.assertTrue(gate_b["promoted"])
            self.assertTrue((tmp_dir / "models" / "profile_b" / "champion" / "approved_model.joblib").exists())

            # Inject shift into db_a and verify drift is detected
            cfg_data["database"]["active"] = "profile_a"
            cfg_file.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
            _populate_raw_table(db_a, _make_synthetic_df(n_rows=180, shift=18.0, dept_shift=True))

            run_feature_engineering(cfg_file, run_ts="run_2")
            run_batch_inference(cfg_file, run_ts="run_2")
            drift_hit = release_and_monitor(cfg_file, run_ts="run_2")
            self.assertTrue(drift_hit["drift_detected"])
            self.assertIn("Age", drift_hit["drifted_features"])
            self.assertIn("Department", drift_hit["drifted_categories"])

            # Retention keeps latest 1 run dir for profile_a
            cleanup_res = cleanup_old_artifacts(cfg_file)
            self.assertEqual(cleanup_res["removed_run_dirs"], 1)

    def test_data_quality_gate_rejects_excessive_nulls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "bad.sqlite"
            df = pd.DataFrame(
                {
                    "EmployeeNumber": np.arange(1, 61),
                    "Age": [np.nan] * 50 + list(range(25, 35)),
                    "Department": ["Sales"] * 60,
                    "Attrition": ["No"] * 40 + ["Yes"] * 20,
                }
            )
            _populate_raw_table(db_path, df)
            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "bad_db",
                            "profiles": {
                                "bad_db": {
                                    "dialect": "sqlite",
                                    "database": str(db_path),
                                    "tables": {
                                        "raw_table": "raw_hr",
                                        "predictions_table": "ml_predictions",
                                        "monitoring_table": "drift_monitoring_logs",
                                    },
                                    "preprocessing": {
                                        "id_column": "EmployeeNumber",
                                        "target_column": "Attrition",
                                        "positive_label": "Yes",
                                        "negative_label": "No",
                                        "numeric_features": ["Age"],
                                        "categorical_features": ["Department"],
                                        "min_rows": 50,
                                        "max_null_ratio": 0.40,
                                    },
                                }
                            },
                        },
                        "paths": {
                            "runs_dir": str(tmp_dir / "runs"),
                            "models_dir": str(tmp_dir / "models"),
                            "outputs_dir": str(tmp_dir / "outputs"),
                        },
                    }
                ),
                encoding="utf-8",
            )
            bootstrap_and_preflight(cfg_file)
            with self.assertRaises(ValueError):
                run_feature_engineering(cfg_file, run_ts="bad_run")

    def test_drift_algorithms_discrete_psi_categorical_and_prediction(self) -> None:
        rng = np.random.default_rng(7)
        ref_df = pd.DataFrame(
            {
                "num_cont": rng.normal(40, 5, 400),
                "likert": rng.choice([1, 2, 3, 4], size=400, p=[0.25, 0.25, 0.25, 0.25]),
                "dept": rng.choice(["Eng", "Sales", "HR"], size=400, p=[0.5, 0.3, 0.2]),
            }
        )
        cur_df = pd.DataFrame(
            {
                "num_cont": rng.normal(55, 5, 400),
                "likert": rng.choice([1, 2, 3, 4], size=400, p=[0.05, 0.05, 0.20, 0.70]),
                "dept": rng.choice(["Eng", "Sales", "Ops"], size=400, p=[0.1, 0.7, 0.2]),
            }
        )
        self.assertGreater(calculate_psi(ref_df["likert"], cur_df["likert"]), 0.25)

        num_details, drifted_num = evaluate_numeric_drift(
            ref_df, cur_df, ["num_cont", "likert"], 0.15, 0.05, 0.25
        )
        self.assertEqual(set(drifted_num), {"num_cont", "likert"})
        self.assertTrue(num_details["num_cont"]["ks_drifted"])

        cat_details, drifted_cat = evaluate_categorical_drift(
            ref_df, cur_df, ["dept"], 0.15, 0.05, 0.25, 0.05
        )
        self.assertEqual(drifted_cat, ["dept"])
        self.assertGreater(cat_details["dept"]["unseen_share"], 0.10)

        pred_drift = evaluate_prediction_drift(
            pd.Series(rng.uniform(0.05, 0.25, 300)),
            pd.Series(rng.uniform(0.60, 0.90, 300)),
            0.15,
            0.05,
            0.25,
        )
        self.assertTrue(pred_drift["drifted"])

    def test_challenger_champion_prevents_degraded_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_df = _make_synthetic_df(n_rows=180, shift=0.0)
            db_path = tmp_dir / "cc.sqlite"
            _populate_raw_table(db_path, base_df)
            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "cc_db",
                            "profiles": {
                                "cc_db": {
                                    "dialect": "sqlite",
                                    "database": str(db_path),
                                    "tables": {
                                        "raw_table": "raw_hr",
                                        "predictions_table": "ml_predictions",
                                        "monitoring_table": "drift_monitoring_logs",
                                    },
                                    "preprocessing": {
                                        "id_column": "EmployeeNumber",
                                        "target_column": "Attrition",
                                        "positive_label": "Yes",
                                        "negative_label": "No",
                                        "numeric_features": ["Age", "YearsAtCompany"],
                                        "categorical_features": ["Department", "OverTime"],
                                        "min_rows": 50,
                                        "max_null_ratio": 0.4,
                                    },
                                    "model": {
                                        "n_estimators": 40,
                                        "max_depth": 6,
                                        "min_samples_leaf": 2,
                                        "gate_metric": "f1_score",
                                        "min_gate_score": 0.65,
                                        "champion_regression_tolerance": 0.02,
                                    },
                                }
                            },
                        },
                        "paths": {
                            "runs_dir": str(tmp_dir / "runs"),
                            "models_dir": str(tmp_dir / "models"),
                            "outputs_dir": str(tmp_dir / "outputs"),
                        },
                    }
                ),
                encoding="utf-8",
            )
            bootstrap_and_preflight(cfg_file)
            run_feature_engineering(cfg_file, run_ts="champ_1")
            gate1 = run_training_and_gate(cfg_file, run_ts="champ_1")
            self.assertTrue(gate1["promoted"])

            # Corrupt target signal completely so challenger underperforms prior champion
            rng = np.random.default_rng(99)
            bad_df = base_df.copy()
            bad_df["Attrition"] = rng.choice(["Yes", "No"], size=len(bad_df))
            _populate_raw_table(db_path, bad_df)

            run_feature_engineering(cfg_file, run_ts="chall_2")
            gate2 = run_training_and_gate(cfg_file, run_ts="chall_2")
            self.assertFalse(gate2["promoted"])
            self.assertTrue(gate2["champion_available"])

            # Champion metadata must still point to champ_1
            meta = json.loads(
                (tmp_dir / "models" / "cc_db" / "champion" / "model_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(meta["model_version"], "champ_1")

    def test_all_four_airflow_dags_parse_without_errors(self) -> None:
        from airflow.models import DagBag

        dag_bag = DagBag(dag_folder=str(PROJECT_ROOT / "dags"), include_examples=False)
        self.assertEqual(dag_bag.import_errors, {}, f"DAG import errors: {dag_bag.import_errors}")
        expected = {
            "00_full_pipeline_dag",
            "01_features_dag",
            "02_train_model_dag",
            "03_inference_release_dag",
        }
        self.assertTrue(expected.issubset(set(dag_bag.dags.keys())))
        for dag_id in expected:
            self.assertFalse(
                dag_bag.dags[dag_id].is_paused_upon_creation,
                f"{dag_id} should have is_paused_upon_creation=False for one-click readiness",
            )

    def test_airflow_preflight_tasks_fail_fast_on_missing_source_table(self) -> None:
        from unittest.mock import patch

        from airflow.exceptions import AirflowFailException
        from airflow.models import DagBag

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "missing_db",
                            "profiles": {
                                "missing_db": {
                                    "dialect": "sqlite",
                                    "database": str(tmp_dir / "empty.sqlite"),
                                    "tables": {
                                        "raw_table": "raw_hr",
                                        "predictions_table": "ml_predictions",
                                        "monitoring_table": "drift_monitoring_logs",
                                    },
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            dag_bag = DagBag(dag_folder=str(PROJECT_ROOT / "dags"), include_examples=False)
            fake_ctx = {"params": {"config_path": str(cfg_file), "db_profile": ""}}

            for dag_id in ("00_full_pipeline_dag", "01_features_dag"):
                task_obj = dag_bag.dags[dag_id].get_task("preflight_and_bootstrap")
                fn = task_obj.python_callable
                with patch(f"{fn.__module__}.get_current_context", return_value=fake_ctx):
                    with self.assertRaises(AirflowFailException) as ctx:
                        fn()
                    self.assertIn("missing", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
