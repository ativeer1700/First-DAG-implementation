# Multi-Database Continuous ML & Drift Detection Pipeline

End-to-end employee attrition prediction, drift monitoring, and automated self-healing retraining pipeline orchestrated on **Apache Airflow 3** + **Docker** + **PostgreSQL**.

---

## Architecture & DAGs

Four Airflow DAGs are registered (all unpaused on creation):

| DAG ID | Purpose | Trigger Mode |
|---|---|---|
| **`00_full_pipeline_dag`** *(Recommended)* | **One-click end-to-end pipeline** running strict preflight/DB validation → feature engineering → training + quality/champion gate → batch inference → DB publish + multi-modal drift monitoring → conditional drift retrain + redeploy → artifact retention cleanup inside a single DAG Run (`TaskGroup`s). | `@daily` or **1 click in Airflow UI** |
| **`01_features_dag`** | Standalone Stage 1 (preflight + feature extraction), chaining into `02` → `03`. | Manual |
| **`02_train_model_dag`** | Standalone Stage 2 (training + challenger/champion gate), optionally chaining into `03`. | Manual / Chained |
| **`03_inference_release_dag`** | Standalone Stages 3 & 4 (batch inference, DB publish, drift monitoring), chaining into `02` on drift. | Manual / Chained |

---

## Switching Databases via `config/config.yaml`

Open [config/config.yaml](config/config.yaml) and change a single field — `database.active`:

```yaml
database:
  # Switch between "mfg_postgres" and "ibm_hr_postgres" (or add a custom profile)
  active: "mfg_postgres"
```

Included PostgreSQL profiles (pipeline preflight strictly verifies the source table is already present and populated—it never loads CSVs automatically, and stops safely with an explicit error if missing or empty):
1. **`mfg_postgres`** (`mldb.raw_employee_terminations`) — manufacturing employee records, deduplicated to latest snapshot per `EmployeeID`, predicting `STATUS = TERMINATED`.
2. **`ibm_hr_postgres`** (`ibm_mldb.raw_ibm_hr_attrition`) — IBM HR Analytics employee records, predicting `Attrition = Yes`.

Because `./config` is volume-mounted at `/opt/airflow/config`, saving `config/config.yaml` and clicking **Trigger DAG** on `00_full_pipeline_dag` in the Airflow UI (`http://localhost:8080`) immediately runs the entire pipeline against the newly selected database — **no code changes or container restarts required**. Each profile isolates its own champion/versioned models under `data/models/<profile>/`.

---

## Drift Detection Algorithms & Why Each Is Used

* **Numeric Features (`ks_2samp` + `PSI`):** Non-parametric 2-sample Kolmogorov-Smirnov test requires **both** effect size (`ks_stat > 0.15`) **and** significance (`p_value < 0.05`) to avoid false alarms on large datasets, paired with 10-bin **Population Stability Index (PSI > 0.25)** (with discrete-category handling for low-cardinality integer ratings).
* **Categorical Features (`Jensen-Shannon` + `Chi-Square` + `PSI` + `Unseen Share`):** Since KS tests do not apply to unordered categories, categorical features are monitored using symmetric Jensen-Shannon distance, expected-count-grouped Chi-Square Goodness-of-Fit, categorical PSI, and unseen-category share.
* **Prediction Drift (`ks_2samp` + `PSI` on probabilities):** Monitors shifts in `termination_probability` between training reference predictions and current batch scores to catch interaction shifts even before delayed ground-truth labels arrive.

---

## Quick Start (One-Click Ready)

1. Build and start the stack:
   ```bash
   docker compose up -d --build
   ```
2. Ensure your configured PostgreSQL source table in `config/config.yaml` is populated (for local sample testing, you can load the sample datasets manually with `python scripts/load_data_to_postgres.py --all`).
3. Open Airflow UI at `http://localhost:8080` (credentials from `.env` / default `airflow` / `airflow`).
4. Click **Trigger DAG (▶)** on **`00_full_pipeline_dag`**.
5. To test automated drift detection & self-healing retraining from host:
   ```bash
   python scripts/simulate_drift.py apply
   # Trigger 00_full_pipeline_dag in Airflow UI to observe drift detection + retrain + redeploy
   python scripts/simulate_drift.py restore
   ```
6. Run unit & DAG tests:
   ```bash
   python -m unittest discover -s tests -v
   ```
