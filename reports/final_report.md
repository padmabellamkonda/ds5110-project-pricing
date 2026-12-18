# Boston Short-Term Rentals: Pricing

**DS 5110: Essentials of Data Science | Fall 2026 | Team: Ehsanul Hakib, Padma Bellamkonda, Sandeep Samuel Jayakumar**

## 1. Motivation
Our central question is: *What drives nightly prices of short-term rentals in Boston, and how much of the variation in price can location alone explain?* Our target population consists of public Boston Airbnb listings that appear in the Inside Airbnb snapshots (June 15 and September 19, 2026), and our outcome variable is log nightly price from `listings.csv.gz`. Our focus shifted slightly from treating "location" as a single fixed effect to comparing multiple measures of location—neighbourhood labels (`neighbourhood_cleansed`) and cubic latitude/longitude—against property characteristics, because preliminary checks showed location is heavily confounded with room type and size.

## 2. Data
We use two public Boston snapshots from [Inside Airbnb](https://insideairbnb.com/get-the-data/) (licensed CC BY 4.0): **June 15, 2026** as our build snapshot (4,378 listings, 1,406 hosts, 1,611,110 calendar rows, 252,910 reviews) and **September 19, 2026** as our unseen test snapshot (4,368 listings, 1,395 hosts, 1,594,327 calendar rows, 267,731 reviews). Raw files are verified against `MANIFEST.sha256` via `make data` and documented in the data card (`data/README.md`).

Our data audit (`docs/data_audit.md`) and validation suite (`src/validate.py`, `docs/validation_report.md`) pass 23 blocking error rules per snapshot and log 14 known-issue warnings. Key problems and how we handled them include:
- **Missing price:** 685 listings (16%) in June and 882 (20%) in September have no price; because the calendar file has no price column, unpriced listings are excluded from modeling, leaving 3,693 priced listings in June.
- **Empty `host_since`:** 100% of `host_since` values are empty in both snapshots and are excluded from the models.
- **Unmatched calendar rows and duplicate review IDs:** 36 calendar listings (13,140 rows) have no matching row in the June listings file, and 886 review IDs repeat in September, so joins explicitly validate cardinality and row counts (`checked_merge`) and review IDs are not used as a sole primary key.

**What the data cannot answer:**
1. *It is a scrape, not all of Boston.* Listings hidden, removed, or never displayed by Airbnb are excluded, so our R² values describe only public snapshot listings.
2. *Price is a listed daily rate, not what guests paid.* Checkout cleaning fees, service fees, and final transaction prices are absent.
3. *No single value represents "location alone."* Results differ depending on whether location is encoded as neighbourhood label or latitude/longitude.
4. *Neighbourhood is confounded with room type and size.* Entire homes cluster downtown, so observational snapshots cannot establish causal effects.

## 3. Methods
Our reproducible pipeline runs end-to-end via `make all` in roughly 40 seconds on a fresh clone:
1. **Cleaning and storage (`src/clean.py`, `src/load_sqlite.py`, `src/to_parquet.py`, `src/calendar_summary.py`):** Prices and bathroom counts are parsed in vectorized column operations without row loops. Joins enforce declared cardinality and row-count checks (June: 4,414 rows in, 4,414 out). Hosts are normalized into a separate table (1,406 hosts in June) linked by foreign key. Calendar files are stored as Parquet and summarized in DuckDB using a `LAG` window query.
2. **Modeling (`src/model.py`):** We fit nested linear regression models (plus Ridge regression in our baseline pipeline) on log nightly price with missing-value imputation and TF-IDF vectorization fit strictly inside each training fold to prevent leakage.
3. **Validation and uncertainty (`src/model.py`, `src/interval.py`):** Build-set models are evaluated with 5-fold cross-validation on June 2026. Because individual hosts operate multiple listings, we compute a 95% **host-bootstrap confidence interval** (resampling hosts rather than individual listings) for the incremental R² gain of adding neighbourhood on top of listing features.

*Track pitfall (Pricing):* To separate neighbourhood association from property mix, we compare neighbourhood alone, room type alone, listing features without location, and all features together, and we interpret the resulting coefficients strictly as associations rather than causal effects.

## 4. Results
On the 3,693 priced June 2026 listings (5-fold CV, log nightly price), property characteristics explain far more price variation than location:

| Predictors | Cross-Validated R² (June 2026) |
| :--- | :---: |
| Neighbourhood alone | 0.13 |
| Latitude and longitude alone (cubic) | 0.09 |
| Room type alone | 0.33 |
| Neighbourhood + room type | 0.37 |
| Listing features, no location | 0.78 |
| Neighbourhood + room type + listing features | 0.81 |
| Full model + listing description text (Model H) | 0.82 |

Location alone explains 0.13 (neighbourhood label) or 0.09 (cubic coordinates), while room type, size, and amenities alone reach **0.78**. Adding neighbourhood on top of listing features increases R² from **0.78 to 0.81** (+3.0 percentage points), with a **95% host-bootstrap confidence interval of 1.9 to 4.1 percentage points** (`docs/interval.md`). Adding text features (Model H) raises R² by only ~1.3 percentage points, which is smaller than the fold-to-fold spread (~3 percentage points), so we do not treat it as a clear improvement. Residual plots and the table of the 10 largest errors are generated by the pipeline in `docs/model_results.md` and `docs/figures/2_model_r2.png`.

## 5. Performance on New Data (September 2026)
- **Locked commit hash:** `0d534a3`
- **Comparison:** With no refitting, the full model's R² dropped from **0.81** (June 2026 CV) to **0.60** on the unseen September 2026 snapshot.
- **Why it dropped:** September log prices have a noticeably smaller spread than June (standard deviation **0.75** vs. **0.90**), meaning there is less overall variation for the model to explain, alongside several extreme long-stay outliers that produce very large squared errors.
- **Did the finding hold?** Qualitatively, yes: property characteristics remain far more informative than neighbourhood alone, though the exact R² value does not transfer unchanged across seasons. Next checks should test separating short-stay and long-stay (29+ night) regimes and checking whether seasonal price compression explains the remaining gap.

## 6. Limits and failure modes
- **Long-stay regime mismatch:** All 10 of the model's largest June prediction errors are long-stay listings with a minimum stay of 29 nights or more, and the model underpredicted every one of them (e.g., an entire home listed at $3,689 predicted at $192; a private room listed at $1,215 predicted at $89). Long stays account for 34% of listings and 45% of squared error, with the worst 1% of listings driving 18% of total squared error.
- **Non-causal, confounded coefficients:** Because entire homes cluster in central neighbourhoods, neighbourhood coefficients absorb differences in housing stock and amenities. A higher coefficient does not establish that moving a listing to another neighbourhood would cause its price to rise.
- **Scrape scope:** Our findings cover only public listed daily rates from two Inside Airbnb snapshots and exclude unlisted/hidden properties, other booking platforms, and checkout cleaning/service fees.

**Stakeholder takeaway:** Hosts should benchmark pricing against comparable property types and sizes first, then adjust modestly for neighbourhood. Policymakers should recognize that neighbourhood price gaps largely reflect housing-stock differences rather than pure location premiums.

## 7. Contributions and AI use
**Padma Bellamkonda (`padmabellamkonda`)**
As repository owner and data lead, Padma established the initial modeling work (PR #1) and EDA/GitHub Pages deliverables (PR #7). She then built the vectorized cleaning pipeline (`src/clean.py`), separate hosts table, Parquet and DuckDB calendar workflow, and data card (PR #10), and implemented the 95% host-bootstrap confidence interval for the main finding (PR #13).
*AI use:* Used Claude Code (Anthropic) to draft `src/clean.py`, the hosts table, `src/to_parquet.py`, `src/calendar_summary.py`, unit tests, and `eda.py`/`Makefile` targets. Outputs were checked by running each pipeline step locally, inspecting outputs against the raw data, and testing `make all` in a fresh clone.

**Ehsanul Hakib (`Ehsanhakib`)**
Ehsanul updated the README contribution log (PR #3) and built the reproducible data audit script (`src/audit.py`), `docs/data_audit.md`, and `make audit` target while fixing `MANIFEST.sha256` line endings (PR #6, superseding closed PR #5). He implemented the baseline Ridge pipeline with in-pipeline imputation (PR #8) and added text feature engineering for Model H (PR #12), followed by the `fix-model-h-description` branch switching Model H from listing title (`name`) to `description`.
*AI use:* Used Claude Code (Anthropic) and Gemini (Google) to draft the baseline Ridge pipeline, pipeline tests, text-feature updates, and documentation in `README.md` and the report. Outputs were checked by running `make model` and `make test` locally, verifying `git diff` changes, and confirming generated metrics in `metrics/models.json`.

**S. S. Jayakumar (`ssjayakumar`)**
S. S. Jayakumar built the repository skeleton, pinned `requirements.txt`, and initial `Makefile` targets (PR #2), and documented the Week 1 README run instructions, AI use statement, and attribution (PR #4). As model lead, they implemented the validation suite (`src/validate.py`), nested linear models (`src/model.py`), and write-up (PR #9), followed by residual diagnostics and long-stay failure-mode analysis (PR #11).
*AI use:* Used Claude Code (Anthropic) to draft the repository skeleton, `Makefile` targets, and README run instructions, and to inspect repository state on GitHub. Outputs were verified by running `make all`, confirming passing tests and validation error rules, and checking model numbers directly against the raw data during PR reviews.
