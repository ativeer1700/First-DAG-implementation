# Production Deployment & MLOps Architecture (Airflow + External MLflow + Postgres)

## 1. Architecture Overview

This pipeline integrates **Apache Airflow** (orchestration), **PostgreSQL** (historical/monthly employee tables + audit logs), **Pickle (`.pkl`)** model serialization, and **MLflow** (experiment tracking, Model Registry, Champion-vs-Challenger governance, and drift observability).

```mermaid
flowchart LR
    subgraph Host["External MLflow Server (Outside Docker)"]
        MLF["MLflow Tracking & Registry Server<br/>localhost:5001 (--serve-artifacts)"]
        MDB[("MLflow Backend Store<br/>SQLite locally / Postgres RDS in prod")]
        MART[("Artifact Store<br/>data/mlflow/artifacts locally / S3 or GCS in prod")]
        MLF --> MDB
        MLF --> MART
    end

    subgraph AirflowCluster["Apache Airflow Docker Cluster (mlflow-skinny)"]
        DAG0["00_full_pipeline_dag<br/>01_features -> 02_train -> 03_inference -> 04_drift -> 05_retrain"]
    end

    subgraph DataDB["Application Database (ml-postgres)"]
        HIST[("Historical Labeled Tables<br/>(Jan, Feb, raw_table)")]
        MONTH[("Monthly Unlabeled Table<br/>(e.g. march_2026)")]
        DRIFT[("drift_monitoring_logs")]
    end

    DAG0 <-->|"Auto-discovers historical vs.<br/>empty-slot monthly tables"| DataDB
    DAG0 -->|"Writes predictions IN-PLACE<br/>(or ml_predictions for 80/20 split)"| MONTH
    DAG0 -->|"Appends drift summary"| DRIFT
    DAG0 <-->|"Parent-Child Runs, @champion/@challenger,<br/>approved_model.pkl, drift_logs/"| MLF
```

---

## 2. How MLflow Tracks Every Run, Model Version & Drift Event

### A. Nested Pipeline Runs (Per Airflow Execution)
Every Airflow run (`run_ts`) creates one **parent run** (`pipeline__<run_ts>`) in the profile's experiment (`mlops_mfg_postgres` or `mlops_ibm_hr_postgres`) and nests stage runs beneath it via `mlflow.parentRunId`:
1. `01_features__<run_ts>`: Records `prediction_source`, `prediction_target_table`, `historical_tables`, `train_rows`, `inference_rows`, class counts, and `features/feature_split_summary.json`.
2. `02_train_champion_challenger__<run_ts>`:
   - Logs both **Challenger** and **Champion** metrics side-by-side (`challenger_accuracy`, `challenger_f1_score`, `challenger_roc_auc`, `champion_accuracy`, `champion_f1_score`, `champion_roc_auc`, `gate_score_delta`, `promoted`).
   - Logs the MLflow `sklearn` model (`SERIALIZATION_FORMAT_PICKLE`) **and** the raw pickle file at `pickle_model/approved_model.pkl`, plus `champion_challenger/champion_vs_challenger_comparison.json` and `.csv`.
3. `03_inference__<run_ts>`: Records the exact `model_version_used`, `mlflow_model_version`, `model_uri` (`models:/attrition_<profile>@champion`), `model_source` (`mlflow_registry` or `local_pickle_fallback`), `prediction_target_table`, and predicted risk counts.
4. `04_drift_monitoring__<run_ts>`:
   - Logs aggregate drift metrics (`drift/max_ks_stat`, `drift/max_psi`, `drift/max_js_distance`, `drift/prediction_ks_stat`, `drift/drift_detected_flag`).
   - Logs **per-feature drift metrics** (`drift/feature/<col>/ks_stat`, `psi`, `p_value`, `js_distance`, `chi2_p_value`, `unseen_share`) so MLflow charts track feature drift over time.
   - Uploads structured `drift_logs/` artifacts (`drift_status.json`, `numeric_feature_drift.csv`, `categorical_feature_drift.csv`, `drift_summary.txt`).

### B. Champion vs. Challenger Governance & Instant Rollback
Models are registered per profile (`attrition_mfg_postgres`, `attrition_ibm_hr_postgres`) with Model Registry aliases:
- **`@champion`**: Active production model loaded by Stage 3 (`03_inference.py`).
- **`@challenger`**: Most recently evaluated candidate model version (retained on rejected versions so failed/degraded challengers are auditable alongside the active `@champion`).
- **`@previous_champion`**: Prior champion retained upon promotion for zero-downtime rollback:
  ```python
  from mlflow.tracking import MlflowClient
  client = MlflowClient()
  prev = client.get_model_version_by_alias("attrition_mfg_postgres", "previous_champion")
  client.set_registered_model_alias("attrition_mfg_postgres", "champion", prev.version)
  ```

---

## 3. Historical vs. Monthly Input Table Discovery & In-Place Predictions

Stage 1 (`src/ml_pipeline/db.py` & `src/ml_pipeline/features.py`) resolves data routing automatically:

| Priority | Condition Detected in Active DB | `prediction_source` | Training Source | Inference Source | Prediction Write Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `params.inference_table` / `config.tables.inference_table` set OR auto-discovered table matching feature schema with empty attrition slots (`target_column` missing or `NULL`) | `inference_table` | Labeled historical rows across historical table(s) | Monthly input table | **In-place** inside that monthly table (`predicted_termination`, `termination_probability`, `model_version`, `inference_run_ts`, `predicted_at`) |
| **2** | Single table where some rows have `target_column IS NULL` or blank | `null_target` | Labeled rows in `raw_table` | `NULL`-target rows in `raw_table` | **In-place** on those `NULL`-target rows in `raw_table` |
| **3** | All rows labeled (current state; no monthly table yet) | `split_80_20` | Deterministic stratified 80% of deduplicated rows | Remaining 20% with `target` stripped | `ml_predictions` (`raw_table` remains untouched) |

---

## 4. Production Deployment Guide

### Local External MLflow + Docker Airflow
1. **Start External MLflow Server** (runs outside Docker on port `5001` so it stays isolated from Airflow and avoids macOS ControlCenter on `5000`):
   ```bash
   ./scripts/start_mlflow.sh start   # or ./scripts/start_mlflow.sh foreground
   ```
   Airflow containers connect via `MLFLOW_TRACKING_URI=http://host.docker.internal:5001` and upload/download `.pkl` and drift artifacts over HTTP (`--serve-artifacts`). Airflow workers install `mlflow-skinny` (client-only) so Flask/Gunicorn/SQLAlchemy versions never clash with Apache Airflow.
2. **Start / Rebuild Airflow**:
   ```bash
   docker compose up -d --build
   ```

### Cloud / Enterprise Production Topology
To promote this exact setup to staging or production:
1. **MLflow Backend Store**: Point `MLFLOW_BACKEND_STORE_URI` to a managed PostgreSQL database (e.g., `postgresql+psycopg2://mlflow:<secret>@prod-rds:5432/mlflow_db`) rather than local SQLite so concurrent Celery/Kubernetes Airflow workers write safely.
2. **MLflow Artifact Store**: Point `--artifacts-destination` to durable object storage (`s3://company-ml-artifacts/mlflow` or `gs://company-ml-artifacts/mlflow`) with `--serve-artifacts` (or IAM-scoped direct S3 access), behind TLS + OIDC/reverse-proxy authentication.
3. **Airflow Environment Variables**: Inject `MLFLOW_TRACKING_URI=https://mlflow.internal.company.com`, `MLFLOW_TRACKING_TOKEN` (if auth enabled), and `MLFLOW_HTTP_REQUEST_TIMEOUT=15` via Secret Manager / Kubernetes Secrets, keeping `mlflow.strict: true` in production `config.yaml` so silent tracking loss never goes unnoticed.
4. **Database Credentials**: Set `airflow_conn_id` in `config/config.yaml` to store PostgreSQL/MySQL credentials in Airflow Connections (encrypted via Fernet) rather than env vars.
