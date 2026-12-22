# Multi-Database Continuous ML Pipeline on Apache Airflow + MLflow

Production-ready Apache Airflow + Papermill + PostgreSQL + MLflow pipeline supporting multi-database profiles, automated historical vs. monthly empty-slot table discovery, in-place monthly predictions, pickle (`.pkl`) model governance (`@champion` / `@challenger`), and multi-modal statistical drift detection (KS, PSI, Jensen–Shannon, Chi-Square, unseen categories, and prediction drift).

## Key Capabilities

- **External MLflow Integration (`src/ml_pipeline/mlflow_tracking.py`, `scripts/start_mlflow.sh`):**
  - Connects Dockerized Airflow (`mlflow-skinny`) cleanly to an external host MLflow server (`http://localhost:5001` on host / `http://host.docker.internal:5001` in containers, avoiding macOS port `5000`).
  - Nested parent-child runs per Airflow execution (`01_features` -> `02_train_champion_challenger` -> `03_inference` -> `04_drift_monitoring`).
  - Model Registry aliases (`@champion`, `@challenger`, `@previous_champion`) per database profile (`attrition_mfg_postgres`, `attrition_ibm_hr_postgres`), side-by-side champion vs. challenger comparison tables, raw `approved_model.pkl` artifacts, and per-feature drift logs (`drift_logs/`).
- **Pickle Model Storage (`src/ml_pipeline/train.py`, `src/ml_pipeline/inference.py`):**
  - Saves versioned and champion models as standard Python `.pkl` files (`approved_model.pkl`), registered in MLflow with `SERIALIZATION_FORMAT_PICKLE`.
  - Stage 3 loads `@champion` directly from MLflow Model Registry (with local `approved_model.pkl` fallback).
- **Auto-Discovered Monthly Tables, In-Place Predictions & 80/20 Split (`src/ml_pipeline/db.py`, `src/ml_pipeline/features.py`, `src/ml_pipeline/drift.py`):**
  - Automatically identifies historical labeled tables vs. monthly tables with empty attrition slots (or uses `params.inference_table` override), writing predictions **in-place** into the target monthly table.
  - Falls back to a deterministic stratified **80/20 split** (`split_80_20`) when all rows are historical labeled data (80% training, 20% target-stripped inference written to `ml_predictions`), keeping `raw_table` untouched.

See [docs/DEPLOYMENT_ARCHITECTURE.md](docs/DEPLOYMENT_ARCHITECTURE.md) for the complete production deployment architecture, rollback guide, and routing rules.

## Quick Start & Verification

1. Start the external MLflow server on port `5001`:
   ```bash
   ./scripts/start_mlflow.sh start
   ```
   Open MLflow UI at `http://localhost:5001`.
2. Run the unit and integration test suite:
   ```bash
   .venv/bin/python -m unittest -v tests/test_pipeline.py
   ```
3. Optional: materialize a 20% unlabeled monthly test table in PostgreSQL (only when ready to test monthly in-place writes):
   ```bash
   .venv/bin/python scripts/prepare_monthly_split.py --profile mfg_postgres --inference-table march_2026
   ```
