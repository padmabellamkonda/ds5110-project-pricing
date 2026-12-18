.PHONY: all data env audit validate eda site sqlite parquet calendar train model interval test
RELEASE_URL = https://github.com/padmabellamkonda/ds5110-project-pricing/releases/download/v0.1-data

SHA_CHECK := $(shell command -v sha256sum >/dev/null 2>&1 && echo "sha256sum -c" || echo "shasum -a 256 -c")

FILES = 2026-06-15_listings.csv.gz 2026-06-15_calendar.csv.gz 2026-06-15_reviews.csv.gz 2026-06-15_neighbourhoods.geojson \
        2026-09-19_listings.csv.gz 2026-09-19_calendar.csv.gz 2026-09-19_reviews.csv.gz 2026-09-19_neighbourhoods.geojson

PYTHON := $(shell command -v python3 >/dev/null 2>&1 && echo "python3" || echo "python")

all: data audit sqlite parquet calendar train model interval test eda site
env:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -r requirements.txt

data:
	mkdir -p data/raw
	@for file in $(FILES); do \
		if [ ! -f "data/raw/$$file" ]; then \
			echo "Downloading $$file..."; \
			curl -fL "$(RELEASE_URL)/$$file" -o "data/raw/$$file.part" || { rm -f "data/raw/$$file.part"; echo "ERROR: could not download $$file from $(RELEASE_URL)"; exit 1; }; \
			mv "data/raw/$$file.part" "data/raw/$$file"; \
		fi; \
	done
	$(SHA_CHECK) MANIFEST.sha256
#ADDED - Wk 2
# Profile the data, then check the validation rules. The build stops if a rule is violated.
audit: data
	$(PYTHON) src/audit.py
	$(PYTHON) src/validate.py

# Only the validation rules (also writes docs/validation_report.md).
validate: data
	$(PYTHON) src/validate.py

eda: data
	$(PYTHON) src/eda.py

site: eda model
	mkdir -p docs/figures
	cp reports/eda/1_price_distribution.png docs/figures/
	cp reports/model/2_model_r2.png docs/figures/
	cp reports/model/3_residuals.png docs/figures/
sqlite: data
	$(PYTHON) src/load_sqlite.py

# Calendar files to Parquet (data/derived/), then a DuckDB summary with a window function.
parquet: data
	$(PYTHON) src/to_parquet.py

calendar: parquet
	$(PYTHON) src/calendar_summary.py

train: sqlite
	$(PYTHON) src/train.py

# Nested linear models for the project question; writes metrics/models.json and docs/model_results.md.
model: sqlite
	$(PYTHON) src/model.py

test: sqlite
	$(PYTHON) -m pytest tests

# Bootstrap interval for the main finding; writes metrics/interval.json and docs/interval.md.
interval: sqlite
	$(PYTHON) src/interval.py

report:
	mkdir -p reports
	pandoc reports/final_report.md -o reports/final_report.pdf
