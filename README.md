# Multi-Database Continuous ML Pipeline on Apache Airflow

Production-ready Apache Airflow + Papermill + PostgreSQL ML pipeline supporting multi-database profiles, automated historical vs. new prediction routing, quality & challenger-champion gates, idempotent releases, and multi-modal statistical drift detection (KS, PSI, Jensen–Shannon, Chi-Square, unseen categories, and prediction drift).

## Key Capabilities

- **Real-Company Data Separation (`src/ml_pipeline/db.py`, `src/ml_pipeline/features.py`):**
  - Automatically routes historical labeled training data (`train_features.parquet`) vs. new unlabeled prediction data (`inference_features.parquet`) via a 3-tier strategy:
    1. Dedicated `tables.inference_table` (when configured in `config/config.yaml` and populated),
    2. Single-table `NULL`/blank `target_column` split inside `tables.raw_table`, or
    3. `historical_fallback` (explicitly removing the target column from historical data when no unlabeled rows are present).
  - Fails fast with `SourceTableError` when the target database or required tables are missing or empty—never seeds or fabricates synthetic data.
- **Database-Agnostic Core (`src/ml_pipeline/`):** Reusable SQLAlchemy Core modules supporting PostgreSQL and SQLite across profiles (`mfg_postgres`, `ibm_hr_postgres`).
- **Automated Model Governance (`src/ml_pipeline/train.py`):** Stratified training, configurable quality metric gates (`f1_score` / `roc_auc`), challenger-vs-champion regression checks, and atomic promotion.
- **Multi-Modal Drift & Self-Healing Retraining (`src/ml_pipeline/drift.py`, `dags/00_full_pipeline_dag.py`):** Compares historical training baselines against incoming inference batches and triggers retraining strictly on historical labeled rows when drift occurs.

See [docs/DEPLOYMENT_ARCHITECTURE.md](docs/DEPLOYMENT_ARCHITECTURE.md) for the complete deployment plan, routing rules, and operational guide.

## Quick Verification

Run the unit and integration test suite:

```bash
.venv/bin/python -m unittest -v tests/test_pipeline.py
```

Manual CSV ingestion (no auto-seeding):

```bash
python scripts/load_data_to_postgres.py --profile mfg_postgres
# Or with a dedicated unlabeled inference CSV when tables.inference_table is configured:
python scripts/load_data_to_postgres.py --profile mfg_postgres --inference-csv path/to/new_employees.csv
```
