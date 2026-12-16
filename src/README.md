# src

Pipeline code. Run each step with `make` from the repository root (see the top-level README).

| File | What it does | Make target |
|---|---|---|
| `audit.py` | Profiles the raw snapshots: schema, missingness, price and location anomalies, drift between June and September. Writes `docs/data_audit.md`. | `audit` |
| `validate.py` | Validation rules for the raw snapshots: error rules stop the build, warn rules are counted. Writes `docs/validation_report.md`. | `audit` |
| `load_sqlite.py` | Loads the snapshots into SQLite using `sql/schema.sql`. | `sqlite` |
| `clean.py` | Vectorized cleaning and joins that check their stated row counts. | used by other steps |
| `to_parquet.py` | Converts the calendar files to Parquet in `data/derived/`. | `parquet` |
| `calendar_summary.py` | DuckDB summary of the calendar with a window function. Writes `docs/calendar_summary.md`. | `calendar` |
| `eda.py` | Exploratory figures. | `eda` |
| `train.py` | Baseline Ridge regression pipeline. Writes `metrics/baseline.json`. | `train` |
| `model.py` | Nested linear models on log nightly price, residual diagnostics and the title-text model. Writes `docs/model_results.md` and `metrics/models.json`. | `model` |
