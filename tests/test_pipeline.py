"""Unit and integration tests for the multi-database continuous ML pipeline and Airflow DAGs."""

from __future__ import annotations

import json
import pickle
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
            _populate_raw_table(db_a, _make_synthetic_df(n_rows=500, shift=0.0))
            _populate_raw_table(db_b, _make_synthetic_df(n_rows=500, shift=2.0))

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

            # Run profile_a end-to-end (all labeled -> split_80_20 splits 80% train / 20% target-stripped inference)
            pre = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre["raw_rows"], 500)
            self.assertEqual(pre["prediction_source"], "split_80_20")

            feat = run_feature_engineering(cfg_file, run_ts="run_1")
            self.assertEqual(feat["train_rows"], 400)
            self.assertEqual(feat["inference_rows"], 100)
            self.assertEqual(feat["prediction_source"], "split_80_20")
            inf_df = pd.read_parquet(feat["inference_features_file"])
            self.assertNotIn("target", inf_df.columns)

            gate = run_training_and_gate(cfg_file, run_ts="run_1")
            self.assertTrue(gate["passed_gate"])
            self.assertTrue(gate["promoted"])

            inf = run_batch_inference(cfg_file, run_ts="run_1")
            self.assertEqual(inf["rows"], 100)
            self.assertEqual(inf["prediction_source"], "split_80_20")

            drift_res = release_and_monitor(cfg_file, run_ts="run_1")
            self.assertFalse(drift_res["drift_detected"])
            self.assertEqual(drift_res["prediction_source"], "split_80_20")

            # Retry same run_ts: predictions must remain idempotent (100 rows, not 200)
            release_and_monitor(cfg_file, run_ts="run_1")
            _, _, prof_a_cfg = load_config(cfg_file)
            eng_a, _ = get_engine(prof_a_cfg)
            with eng_a.connect() as conn:
                pred_cnt = conn.execute(text("SELECT COUNT(*) FROM ml_predictions")).scalar_one()
                mon_cnt = conn.execute(text("SELECT COUNT(*) FROM drift_monitoring_logs")).scalar_one()
            eng_a.dispose()
            self.assertEqual(pred_cnt, 100)
            self.assertEqual(mon_cnt, 2)

            # Switch active profile in config.yaml -> profile_b uses isolated DB and pickle model store
            cfg_data["database"]["active"] = "profile_b"
            cfg_file.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
            pre_b = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre_b["active_profile"], "profile_b")
            run_feature_engineering(cfg_file, run_ts="run_b1")
            gate_b = run_training_and_gate(cfg_file, run_ts="run_b1")
            self.assertTrue(gate_b["promoted"])
            pkl_path = tmp_dir / "models" / "profile_b" / "champion" / "approved_model.pkl"
            self.assertTrue(pkl_path.exists())
            with pkl_path.open("rb") as fh:
                loaded_model = pickle.load(fh)
            self.assertTrue(hasattr(loaded_model, "predict_proba"))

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
        import inspect
        from airflow.models import DagBag

        kwargs = {"dag_folder": str(PROJECT_ROOT / "dags")}
        if "include_examples" in inspect.signature(DagBag.__init__).parameters:
            kwargs["include_examples"] = False
        dag_bag = DagBag(**kwargs)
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

            import inspect

            kwargs = {"dag_folder": str(PROJECT_ROOT / "dags")}
            if "include_examples" in inspect.signature(DagBag.__init__).parameters:
                kwargs["include_examples"] = False
            dag_bag = DagBag(**kwargs)
            fake_ctx = {"params": {"config_path": str(cfg_file), "db_profile": ""}}

            for dag_id in ("00_full_pipeline_dag", "01_features_dag"):
                task_obj = dag_bag.dags[dag_id].get_task("preflight_and_bootstrap")
                fn = task_obj.python_callable
                with patch(f"{fn.__module__}.get_current_context", return_value=fake_ctx):
                    with self.assertRaises(AirflowFailException) as ctx:
                        fn()
                    self.assertIn("missing", str(ctx.exception).lower())

    def test_single_table_null_target_splits_historical_and_new_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_file = tmp_dir / "split.sqlite"

            hist_df = _make_synthetic_df(n_rows=140, shift=0.0)
            new_df = _make_synthetic_df(n_rows=15, shift=0.0)
            new_df["EmployeeNumber"] = np.arange(1001, 1016)
            new_df["Attrition"] = [None] * 10 + [""] * 5  # Mixed SQL NULL and blank target

            combined_df = pd.concat([hist_df, new_df], ignore_index=True)
            _populate_raw_table(db_file, combined_df, table_name="raw_hr")

            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "company_db",
                            "profiles": {
                                "company_db": {
                                    "dialect": "sqlite",
                                    "database": str(db_file),
                                    "tables": {
                                        "raw_table": "raw_hr",
                                        "inference_table": None,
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

            pre = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre["labeled_training_rows"], 140)
            self.assertEqual(pre["unlabeled_raw_rows"], 15)
            self.assertEqual(pre["prediction_source"], "null_target")

            feat = run_feature_engineering(cfg_file, run_ts="null_split_1")
            self.assertEqual(feat["prediction_source"], "null_target")
            self.assertEqual(feat["train_rows"], 140)
            self.assertEqual(feat["inference_rows"], 15)
            train_df = pd.read_parquet(feat["train_features_file"])
            inf_df = pd.read_parquet(feat["inference_features_file"])
            self.assertEqual(len(train_df), 140)
            self.assertIn("target", train_df.columns)
            self.assertEqual(len(inf_df), 15)
            self.assertNotIn("target", inf_df.columns)

            gate = run_training_and_gate(cfg_file, run_ts="null_split_1")
            self.assertTrue(gate["promoted"])

            inf = run_batch_inference(cfg_file, run_ts="null_split_1")
            self.assertEqual(inf["rows"], 15)
            self.assertEqual(inf["prediction_source"], "null_target")

            drift_res = release_and_monitor(cfg_file, run_ts="null_split_1")
            self.assertEqual(drift_res["prediction_source"], "null_target")
            self.assertEqual(drift_res["inference_rows"], 15)

            _, _, pcfg = load_config(cfg_file)
            eng, _ = get_engine(pcfg)
            with eng.connect() as conn:
                pred_cnt = conn.execute(text("SELECT COUNT(*) FROM ml_predictions")).scalar_one()
                in_place_updated = conn.execute(
                    text("SELECT COUNT(*) FROM raw_hr WHERE predicted_termination IS NOT NULL")
                ).scalar_one()
                labeled_untouched = conn.execute(
                    text(
                        "SELECT COUNT(*) FROM raw_hr "
                        "WHERE Attrition IS NOT NULL AND TRIM(Attrition) != '' "
                        "AND predicted_termination IS NULL"
                    )
                ).scalar_one()
                mon_row = conn.execute(
                    text("SELECT prediction_source, inference_rows FROM drift_monitoring_logs")
                ).fetchone()
            eng.dispose()
            self.assertEqual(pred_cnt, 0)
            self.assertEqual(in_place_updated, 15)
            self.assertEqual(labeled_untouched, 140)
            self.assertEqual(mon_row[0], "null_target")
            self.assertEqual(mon_row[1], 15)

    def test_dedicated_inference_table_and_longitudinal_snapshot_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_file = tmp_dir / "dedicated.sqlite"

            # Longitudinal snapshots: Employee 1 has 2014 & 2015 labeled history in raw_hr
            hist_df = pd.DataFrame(
                {
                    "EmployeeID": [1, 1] + list(range(2, 102)),
                    "recorddate_key": ["12/31/2014", "12/31/2015"] + ["12/31/2015"] * 100,
                    "age": [30, 31] + [28 + (i % 30) for i in range(100)],
                    "length_of_service": [2, 3] + [1 + (i % 15) for i in range(100)],
                    "Department": ["Sales", "Sales"] + [
                        "Sales" if i % 2 == 0 else "R&D" for i in range(100)
                    ],
                    "STATUS": ["ACTIVE", "TERMINATED"] + [
                        "TERMINATED" if (28 + (i % 30)) > 42 else "ACTIVE" for i in range(100)
                    ],
                }
            )
            _populate_raw_table(db_file, hist_df, table_name="historical_employees")

            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "corp_db",
                            "profiles": {
                                "corp_db": {
                                    "dialect": "sqlite",
                                    "database": str(db_file),
                                    "tables": {
                                        "raw_table": "historical_employees",
                                        "inference_table": "current_employees",
                                        "predictions_table": "ml_predictions",
                                        "monitoring_table": "drift_monitoring_logs",
                                    },
                                    "preprocessing": {
                                        "id_column": "EmployeeID",
                                        "target_column": "STATUS",
                                        "positive_label": "TERMINATED",
                                        "negative_label": "ACTIVE",
                                        "snapshot_date_column": "recorddate_key",
                                        "derived_features": [
                                            {
                                                "name": "hire_age",
                                                "op": "subtract",
                                                "left": "age",
                                                "right": "length_of_service",
                                            }
                                        ],
                                        "numeric_features": ["age", "length_of_service", "hire_age"],
                                        "categorical_features": ["Department"],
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

            # Missing configured inference_table must fail loudly (no synthetic fallback)
            with self.assertRaises(SourceTableError) as missing_inf_ctx:
                bootstrap_and_preflight(cfg_file)
            self.assertIn("current_employees", str(missing_inf_ctx.exception))

            # Populate current_employees WITHOUT target_column and with < min_rows (8 rows, shifted age/dept)
            new_batch = pd.DataFrame(
                {
                    "EmployeeID": np.arange(5001, 5009),
                    "age": [62, 64, 61, 65, 63, 60, 66, 62],
                    "length_of_service": [20, 22, 19, 25, 21, 18, 24, 20],
                    "Department": ["Operations"] * 8,
                }
            )
            _populate_raw_table(db_file, new_batch, table_name="current_employees")

            pre = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre["prediction_source"], "inference_table")
            self.assertEqual(pre["inference_table_rows"], 8)

            feat = run_feature_engineering(cfg_file, run_ts="corp_1")
            self.assertEqual(feat["prediction_source"], "inference_table")
            self.assertEqual(feat["train_rows"], 101)  # 101 unique historical employees
            self.assertEqual(feat["inference_rows"], 8)

            # Verify EmployeeID=1 kept latest snapshot (age=31, target=1) in historical train_features
            train_df = pd.read_parquet(feat["train_features_file"])
            emp1 = train_df[train_df["EmployeeID"] == 1].iloc[0]
            self.assertEqual(emp1["age"], 31)
            self.assertEqual(emp1["target"], 1)

            gate = run_training_and_gate(cfg_file, run_ts="corp_1")
            self.assertTrue(gate["promoted"])

            inf = run_batch_inference(cfg_file, run_ts="corp_1")
            self.assertEqual(inf["rows"], 8)
            self.assertEqual(inf["prediction_source"], "inference_table")

            # Drift compares historical baseline (train_features) against the 8 new inference_table rows
            drift_res = release_and_monitor(cfg_file, run_ts="corp_1")
            self.assertTrue(drift_res["drift_detected"])
            self.assertEqual(drift_res["prediction_source"], "inference_table")
            self.assertEqual(drift_res["prediction_target_table"], "current_employees")
            self.assertEqual(drift_res["inference_rows"], 8)
            self.assertIn("age", drift_res["drifted_features"])
            self.assertIn("Department", drift_res["drifted_categories"])

            # Verify predictions were saved IN-PLACE in current_employees and NOT in ml_predictions
            _, _, corp_cfg = load_config(cfg_file)
            eng_corp, _ = get_engine(corp_cfg)
            with eng_corp.connect() as conn:
                in_place_cnt = conn.execute(
                    text("SELECT COUNT(*) FROM current_employees WHERE predicted_termination IS NOT NULL")
                ).scalar_one()
                ml_pred_cnt = conn.execute(text("SELECT COUNT(*) FROM ml_predictions")).scalar_one()
            eng_corp.dispose()
            self.assertEqual(in_place_cnt, 8)
            self.assertEqual(ml_pred_cnt, 0)

    def test_same_employee_labeled_history_and_null_latest_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_file = tmp_dir / "longitudinal_split.sqlite"
            rows = pd.DataFrame(
                {
                    "EmployeeID": [1, 1] + list(range(2, 62)),
                    "recorddate_key": ["12/31/2014", "12/31/2015"] + ["12/31/2015"] * 60,
                    "age": [35, 36] + [25 + (i % 35) for i in range(60)],
                    "length_of_service": [4, 5] + [1 + (i % 15) for i in range(60)],
                    "Department": ["Sales", "Sales"] + ["R&D" if i % 2 else "Sales" for i in range(60)],
                    "STATUS": ["ACTIVE", None] + [
                        "TERMINATED" if i % 3 == 0 else "ACTIVE" for i in range(60)
                    ],
                }
            )
            _populate_raw_table(db_file, rows, table_name="raw_emp")

            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "long_db",
                            "profiles": {
                                "long_db": {
                                    "dialect": "sqlite",
                                    "database": str(db_file),
                                    "tables": {
                                        "raw_table": "raw_emp",
                                        "inference_table": None,
                                        "predictions_table": "ml_predictions",
                                        "monitoring_table": "drift_monitoring_logs",
                                    },
                                    "preprocessing": {
                                        "id_column": "EmployeeID",
                                        "target_column": "STATUS",
                                        "positive_label": "TERMINATED",
                                        "negative_label": "ACTIVE",
                                        "snapshot_date_column": "recorddate_key",
                                        "numeric_features": ["age", "length_of_service"],
                                        "categorical_features": ["Department"],
                                        "min_rows": 50,
                                        "max_null_ratio": 0.4,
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

            feat = run_feature_engineering(cfg_file, run_ts="long_1")
            self.assertEqual(feat["prediction_source"], "null_target")
            train_df = pd.read_parquet(feat["train_features_file"])
            inf_df = pd.read_parquet(feat["inference_features_file"])

            emp1_train = train_df[train_df["EmployeeID"] == 1].iloc[0]
            emp1_inf = inf_df[inf_df["EmployeeID"] == 1].iloc[0]
            self.assertEqual(emp1_train["age"], 35)
            self.assertEqual(emp1_train["target"], 0)
            self.assertEqual(emp1_inf["age"], 36)
            self.assertNotIn("target", inf_df.columns)

    def test_preflight_errors_when_database_missing(self) -> None:
        from unittest.mock import MagicMock, patch

        from sqlalchemy.exc import OperationalError

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "missing_pg",
                            "profiles": {
                                "missing_pg": {
                                    "dialect": "postgresql+psycopg2",
                                    "host": "ml-postgres",
                                    "port": 5432,
                                    "database": "does_not_exist_db",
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

            fake_engine = MagicMock()
            fake_engine.connect.side_effect = OperationalError(
                "SELECT 1", {}, Exception('FATAL: database "does_not_exist_db" does not exist')
            )
            with patch("ml_pipeline.db.get_engine", return_value=(fake_engine, "missing")):
                with self.assertRaises(SourceTableError) as ctx:
                    bootstrap_and_preflight(cfg_file)
                self.assertIn("does not exist", str(ctx.exception).lower())

    def test_schema_auto_discovery_monthly_tables_and_in_place_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_file = tmp_dir / "monthly.sqlite"

            hist_df = _make_synthetic_df(n_rows=140, shift=0.0)
            _populate_raw_table(db_file, hist_df, table_name="raw_hr")

            march_df = _make_synthetic_df(n_rows=20, shift=0.0).drop(columns=["Attrition"])
            march_df["EmployeeNumber"] = np.arange(2001, 2021)
            _populate_raw_table(db_file, march_df, table_name="march_2026")

            cfg_file = tmp_dir / "config.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "database": {
                            "active": "monthly_db",
                            "profiles": {
                                "monthly_db": {
                                    "dialect": "sqlite",
                                    "database": str(db_file),
                                    "tables": {
                                        "raw_table": "raw_hr",
                                        "inference_table": None,
                                        "auto_discover_inference": True,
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

            pre = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre["prediction_source"], "inference_table")
            self.assertEqual(pre["prediction_target_table"], "march_2026")

            run_feature_engineering(cfg_file, run_ts="m_run_1")
            run_training_and_gate(cfg_file, run_ts="m_run_1")
            run_batch_inference(cfg_file, run_ts="m_run_1")
            release_and_monitor(cfg_file, run_ts="m_run_1")

            _, _, m_cfg = load_config(cfg_file)
            eng, _ = get_engine(m_cfg)
            with eng.connect() as conn:
                march_preds = conn.execute(
                    text("SELECT COUNT(*) FROM march_2026 WHERE predicted_termination IS NOT NULL")
                ).scalar_one()
                ml_preds = conn.execute(text("SELECT COUNT(*) FROM ml_predictions")).scalar_one()
            eng.dispose()
            self.assertEqual(march_preds, 20)
            self.assertEqual(ml_preds, 0)

            # Adding a new pending month table (april_2026) auto-selects it over already-predicted march_2026
            april_df = _make_synthetic_df(n_rows=12, shift=15.0, dept_shift=True)
            april_df["EmployeeNumber"] = np.arange(3001, 3013)
            april_df["Attrition"] = None
            _populate_raw_table(db_file, april_df, table_name="april_2026")

            pre_apr = bootstrap_and_preflight(cfg_file)
            self.assertEqual(pre_apr["prediction_target_table"], "april_2026")
            run_feature_engineering(cfg_file, run_ts="m_run_2")
            run_batch_inference(cfg_file, run_ts="m_run_2")
            drift_apr = release_and_monitor(cfg_file, run_ts="m_run_2")
            self.assertEqual(drift_apr["prediction_target_table"], "april_2026")
            self.assertTrue(drift_apr["drift_detected"])

            eng, _ = get_engine(m_cfg)
            with eng.connect() as conn:
                april_preds = conn.execute(
                    text("SELECT COUNT(*) FROM april_2026 WHERE predicted_termination IS NOT NULL")
                ).scalar_one()
            eng.dispose()
            self.assertEqual(april_preds, 12)

    def test_full_mlflow_integration_champion_challenger_pickle_and_drift(self) -> None:
        from mlflow.tracking import MlflowClient

        from ml_pipeline.mlflow_tracking import load_champion_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_file = tmp_dir / "mlflow_pipe.sqlite"
            mlflow_db = tmp_dir / "mlflow_store.db"
            tracking_uri = f"sqlite:///{mlflow_db}"
            _populate_raw_table(db_file, _make_synthetic_df(n_rows=180, shift=0.0), table_name="raw_hr")

            cfg_file = tmp_dir / "config.yaml"
            cfg_data = {
                "database": {
                    "active": "mlflow_db",
                    "profiles": {
                        "mlflow_db": {
                            "dialect": "sqlite",
                            "database": str(db_file),
                            "tables": {
                                "raw_table": "raw_hr",
                                "inference_table": None,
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
                    },
                },
                "mlflow": {
                    "enabled": True,
                    "tracking_uri": tracking_uri,
                    "experiment_prefix": "test_mlops",
                    "model_name_prefix": "test_attrition",
                    "strict": True,
                    "request_timeout_sec": 10,
                },
                "paths": {
                    "runs_dir": str(tmp_dir / "runs"),
                    "models_dir": str(tmp_dir / "models"),
                    "outputs_dir": str(tmp_dir / "outputs"),
                },
            }
            cfg_file.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

            # Run 1: Initial training promotes v1 -> @champion & @challenger
            run_feature_engineering(cfg_file, run_ts="mlf_1")
            gate1 = run_training_and_gate(cfg_file, run_ts="mlf_1")
            self.assertTrue(gate1["promoted"])
            self.assertEqual(gate1["mlflow_model_version"], "v1")

            inf1 = run_batch_inference(cfg_file, run_ts="mlf_1")
            self.assertEqual(inf1["model_source"], "mlflow_registry")
            self.assertEqual(inf1["mlflow_model_version"], "v1")

            drift1 = release_and_monitor(cfg_file, run_ts="mlf_1")
            self.assertIn("mlflow_run_id", drift1)

            client = MlflowClient(tracking_uri=tracking_uri)
            exp = client.get_experiment_by_name("test_mlops_mlflow_db")
            self.assertIsNotNone(exp)

            runs = client.search_runs(experiment_ids=[exp.experiment_id])
            run_names = {r.data.tags.get("mlflow.runName"): r for r in runs}
            self.assertIn("pipeline__mlf_1", run_names)
            self.assertIn("01_features__mlf_1", run_names)
            self.assertIn("02_train_champion_challenger__mlf_1", run_names)
            self.assertIn("03_inference__mlf_1", run_names)
            self.assertIn("04_drift_monitoring__mlf_1", run_names)
            self.assertEqual(run_names["pipeline__mlf_1"].info.status, "FINISHED")

            train_run = run_names["02_train_champion_challenger__mlf_1"]
            pickle_arts = [a.path for a in client.list_artifacts(train_run.info.run_id, "pickle_model")]
            self.assertIn("pickle_model/approved_model.pkl", pickle_arts)
            cc_arts = [a.path for a in client.list_artifacts(train_run.info.run_id, "champion_challenger")]
            self.assertIn("champion_challenger/champion_vs_challenger_comparison.csv", cc_arts)
            fi_arts = [a.path for a in client.list_artifacts(train_run.info.run_id, "feature_importance")]
            self.assertIn("feature_importance/feature_importance.json", fi_arts)
            fi_dl = client.download_artifacts(
                train_run.info.run_id, "feature_importance/feature_importance.json", tmp
            )
            fi_data = json.loads(Path(fi_dl).read_text(encoding="utf-8"))
            self.assertTrue(fi_data.get("grouped_by_feature"))
            self.assertTrue(fi_data.get("encoded_features"))
            self.assertAlmostEqual(sum(fi_data["grouped_by_feature"].values()), 1.0, places=3)
            self.assertAlmostEqual(sum(fi_data["encoded_features"].values()), 1.0, places=3)

            inf_run = run_names["03_inference__mlf_1"]
            inf_arts = [a.path for a in client.list_artifacts(inf_run.info.run_id, "predictions")]
            self.assertIn("predictions/inference_summary.json", inf_arts)
            self.assertIn("predictions/staged_predictions.parquet", inf_arts)

            drift_run = run_names["04_drift_monitoring__mlf_1"]
            drift_arts = [a.path for a in client.list_artifacts(drift_run.info.run_id, "drift_logs")]
            self.assertIn("drift_logs/drift_status.json", drift_arts)
            self.assertIn("drift_logs/numeric_feature_drift.csv", drift_arts)
            self.assertIn("drift/max_ks_stat", drift_run.data.metrics)

            reg_name = "test_attrition_mlflow_db"
            champ_mv = client.get_model_version_by_alias(reg_name, "champion")
            self.assertEqual(str(champ_mv.version), "1")

            # Run 2: Corrupted labels produce degraded challenger -> v2 gets @challenger, v1 keeps @champion
            rng = np.random.default_rng(123)
            bad_df = _make_synthetic_df(n_rows=180, shift=0.0)
            bad_df["Attrition"] = rng.choice(["Yes", "No"], size=len(bad_df))
            _populate_raw_table(db_file, bad_df, table_name="raw_hr")
            run_feature_engineering(cfg_file, run_ts="mlf_2")
            gate2 = run_training_and_gate(cfg_file, run_ts="mlf_2")
            self.assertFalse(gate2["promoted"])
            self.assertEqual(gate2["mlflow_model_version"], "v2")
            self.assertEqual(gate2["champion_model_version"], "v1")
            self.assertEqual(str(client.get_model_version_by_alias(reg_name, "champion").version), "1")
            self.assertEqual(str(client.get_model_version_by_alias(reg_name, "challenger").version), "2")

            # Verify Stage 2 logged both champion and challenger metrics side-by-side
            runs2 = client.search_runs(
                experiment_ids=[exp.experiment_id],
                filter_string="tags.train_run_ts = 'mlf_2'",
            )
            self.assertEqual(len(runs2), 1)
            self.assertIn("champion_accuracy", runs2[0].data.metrics)
            self.assertIn("challenger_accuracy", runs2[0].data.metrics)
            self.assertEqual(runs2[0].data.tags.get("model_role"), "challenger_rejected")

            # Run 3: Unreachable MLflow URI with strict=False falls back cleanly to local approved_model.pkl
            cfg_data["mlflow"]["tracking_uri"] = "http://127.0.0.1:59999"
            cfg_data["mlflow"]["strict"] = False
            cfg_data["mlflow"]["request_timeout_sec"] = 1
            cfg_file.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
            loaded_cfg, _, _ = load_config(cfg_file)
            fallback_model, fallback_info = load_champion_model(
                loaded_cfg,
                "mlflow_db",
                tmp_dir / "models" / "mlflow_db" / "champion" / "approved_model.pkl",
            )
            self.assertEqual(fallback_info["model_source"], "local_pickle_fallback")
            self.assertTrue(hasattr(fallback_model, "predict"))


if __name__ == "__main__":
    unittest.main()
