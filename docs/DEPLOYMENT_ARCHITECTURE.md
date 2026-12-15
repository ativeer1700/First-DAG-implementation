# Real-Company Deployment Plan & Architecture: Historical Training vs. New Prediction Data

## 1. Purpose & Design Goals

In a production enterprise ML pipeline, **training data** (historical employees whose attrition outcome is already known) and **scoring data** (current or newly ingested employees whose future outcome is unknown) must be handled cleanly without data leakage, fake data generation, or silent failures.

This deployment upgrade makes the pipeline production-ready based on four core architectural decisions:

1. **Hybrid Source Routing (Zero Code Changes Across DB Layouts):** Supports both a dedicated unlabeled scoring table (`tables.inference_table` in `config/config.yaml`) and a single-table setup where unlabeled rows have `NULL` or blank target values.
2. **Strict Historical vs. New Separation with Real-Data Fallback:** Extracts separate `train_features.parquet` (historical labeled rows) and `inference_features.parquet` (new unlabeled rows). When no unlabeled rows exist in the database, it explicitly removes the predicted (`target`) column from historical features and scores them as `historical_fallback`—never inventing or seeding synthetic rows.
3. **Fail-Fast Database Preflight (Zero Synthetic Seeding):** If the configured database or required source table is missing or empty, the pipeline immediately raises `SourceTableError` and halts rather than fabricating or auto-loading seed data.
4. **Targeted Drift Monitoring & Safe Retraining:** Drift checks (KS, PSI, Jensen–Shannon, Chi-Square, and prediction probability drift) compare the champion model's **historical training baseline** strictly against the **new prediction batch**, while retraining uses **only historical labeled rows**.

---

## 2. How the System Knows Which Data Is Historical vs. New

Every run starts with `inspect_source_data_split()` and `bootstrap_and_preflight()` in `src/ml_pipeline/db.py`, followed by `run_feature_engineering()` in `src/ml_pipeline/features.py`.

The database routing layer resolves `prediction_source` using a deterministic 3-tier priority order:

| Priority | Condition Detected in Database | `prediction_source` | What Feeds Training (`train_features.parquet`) | What Feeds Scoring (`inference_features.parquet`) |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `tables.inference_table` is set in `config.yaml` and contains > 0 rows | `inference_table` | Labeled rows in `tables.raw_table` where `target_column` is non-null & non-blank | Rows in `tables.inference_table` (does not require `target_column`) |
| **2** | `tables.inference_table` is `null` (or has 0 rows), and `raw_table` has rows where `target_column` is `NULL` or blank (`""`) | `null_target` | Rows in `tables.raw_table` where `target_column` is non-null & non-blank | Rows in `tables.raw_table` where `target_column IS NULL` or blank |
| **3** | 0 unlabeled rows exist in either `inference_table` or `raw_table` | `historical_fallback` | Labeled rows in `tables.raw_table` | Clean historical features with the `target` (predicted) column removed |

### How Longitudinal Historical Snapshots Are Handled Safely

In multi-year HR snapshot tables (such as `raw_employee_terminations` with `snapshot_date_column: "recorddate_key"`):

- **Historical Training Extraction:** SQLAlchemy queries **only rows with a valid target label** (`target_present_expr`), sorts chronologically by `[id_column, snapshot_date_column]`, and keeps the latest labeled snapshot per employee (`_deduplicate_snapshots`). This guarantees:
  - No duplicate employee IDs leak across train and test splits.
  - If an employee has labeled history (e.g., 2014 `ACTIVE`) and a new unlabeled snapshot (2015 `NULL` target), training cleanly receives the 2014 labeled snapshot while inference receives the 2015 unlabeled snapshot.
- **Unlabeled Batch Extraction:** When `prediction_source` is `inference_table` or `null_target`, Stage 1 inspects the table schema dynamically, projects only feature + ID columns (never requiring `target_column`), enforces `max_null_ratio` quality checks without blocking small daily batches (`>= 1` row instead of `min_rows = 50`), and falls back to historical training medians if a small batch has missing numeric values.

---

## 3. What Each Pipeline Stage & Database Module Does

### Stage 0 — Database Preflight & Schema Migration (`src/ml_pipeline/db.py`)
- Verifies connectivity and confirms the target database and `tables.raw_table` exist and are populated (`> 0` rows).
- If `tables.inference_table` is explicitly configured in `config.yaml`, verifies that table exists in the database (raising `SourceTableError` if missing).
- Never auto-creates missing source tables or auto-seeds CSVs.
- Auto-provisions and migrates output tables (`ml_predictions` and `drift_monitoring_logs`) via `ensure_output_tables()` and `_sync_missing_columns()`, adding provenance columns:
  - `ml_predictions.prediction_source` (`"inference_table"`, `"null_target"`, or `"historical_fallback"`)
  - `drift_monitoring_logs.prediction_source` and `drift_monitoring_logs.inference_rows`

### Stage 1 — Split Feature Engineering (`src/ml_pipeline/features.py` + `notebooks/01_features.ipynb`)
- Uses column-projected SQLAlchemy queries (`select(...)`) to extract historical labeled rows and new prediction rows separately.
- Produces two run-scoped Parquet files under `data/runs/<profile>/<run_ts>/`:
  - `train_features.parquet`: Deduplicated labeled historical rows (`target` + `is_active` included).
  - `inference_features.parquet`: Unlabeled prediction features (`target` explicitly excluded).
- Records `prediction_source`, `train_rows`, and `inference_rows` in `_latest_run.json`.

### Stage 2 — Historical Model Training & Gate (`src/ml_pipeline/train.py` + `notebooks/02_train_model.ipynb`)
- Loads **strictly** `train_features.parquet` (historical labeled rows only; fails if missing or fewer than 2 target classes exist).
- Trains `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` + `RandomForestClassifier(class_weight="balanced")` on a stratified 80/20 split.
- Enforces the configured quality gate (`min_gate_score`) and challenger-vs-champion regression tolerance before atomically promoting the model and saving `reference_features.parquet` (`X_train`) and `reference_predictions.parquet` (`X_test` probabilities).

### Stage 3 — Batch Scoring (`src/ml_pipeline/inference.py` + `notebooks/03_inference.ipynb`)
- Loads the champion model and scores **strictly** `inference_features.parquet` (asserting `"target" not in features_df.columns`).
- Runs binary and probability sanity assertions, attaches `prediction_source`, and stages `staged_predictions.parquet`.

### Stage 4 — Idempotent Release & Drift Monitoring (`src/ml_pipeline/drift.py` + `notebooks/04_release_and_monitor.ipynb`)
- Publishes `staged_predictions.parquet` to `ml_predictions` idempotently (deletes only `(db_profile, inference_run_ts)` rows inside a transaction before appending—no `DROP TABLE`).
- Compares **champion training baseline** (`reference_features.parquet` and `reference_predictions.parquet`) against **current prediction data** (`inference_features.parquet` and `staged_predictions.parquet`) using:
  - Numeric drift: 2-sample KS test + Population Stability Index (PSI).
  - Categorical drift: Jensen–Shannon distance + Chi-Square goodness-of-fit + categorical PSI + unseen-category share.
  - Prediction drift: 2-sample KS + PSI on predicted probabilities.
- Logs results (including `prediction_source` and `inference_rows`) to `drift_monitoring_logs` and triggers retraining strictly on historical `train_features.parquet` if drift exceeds thresholds.

---

## 4. Company Deployment & Operations Guide

### Option A: Single-Table Deployment (`raw_table` with `NULL` Targets)
Keep `inference_table: null` in `config/config.yaml`:
- Historical records are written with known outcomes (`STATUS = 'ACTIVE'` / `'TERMINATED'` or `Attrition = 'Yes'` / `'No'`).
- Newly ingested employees/snapshots to be scored are inserted into the same table with `STATUS = NULL` (or `Attrition = NULL`).
- The pipeline automatically trains on non-null rows and scores only `NULL`-target rows.

### Option B: Dedicated Scoring Table (`tables.inference_table`)
Set `inference_table: "current_employees"` in `config/config.yaml` under the active profile:
- `raw_table` holds historical labeled data for training and baseline generation.
- `current_employees` holds live unlabeled employees (no target column required).
- Optional manual CSV load via CLI:
  ```bash
  python scripts/load_data_to_postgres.py --profile mfg_postgres --inference-csv data/new_employees.csv
  ```

### Option C: Historical Fallback (No Unlabeled Data Yet)
If neither `inference_table` nor `NULL`-target rows contain observations, the pipeline logs `prediction_source = "historical_fallback"`, strips `target` from the historical features, and scores them cleanly without creating synthetic rows.
