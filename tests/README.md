# tests

pytest tests, run with `make test` (or `python -m pytest tests` after `make sqlite`).

| File | Covers |
|---|---|
| `test_audit.py` | the data audit |
| `test_validate.py` | the validation rules: each rule is broken on purpose and must fail with a clear message |
| `test_clean.py` | cleaning and the row counts of the joins |
| `test_train.py` | the baseline pipeline |
| `test_model.py` | the nested models and residual diagnostics |

A few tests are skipped until the data they need exists (`make data`, `make sqlite`, `make calendar`).
