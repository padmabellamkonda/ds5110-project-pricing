 # Boston Short-Term Rentals: Pricing

DS 5110, Fall 2026, Northeastern University. Instructor: Jonathan Mwaura.

Team: Ehsanul, Padma, Sandeep

Track: Pricing

## Question
What drives nightly prices of short-term rentals in Boston, and how much of the variation in price can location alone explain? 

We will answer it with a linear regression on log nightly price, using neighbourhood_cleansed alone and then adding room_type and listing features, from listings.csv.gz. Our target population is public Boston Airbnb listings that appear in the Inside Airbnb snapshots, not all short-term rentals in Boston.

## What this data cannot answer

This data can show how much variation in daily price is explained by neighborhood among listings in the snapshots. It cannot show what causes prices, or what guests pay.

1. **It is a scrape, not all of Boston.** It leaves out listings Airbnb hides, removes, or never shows, so our R² describes only listings in the snapshots.

2. **Price is a daily price, not what guests paid.** The data dictionary says only "daily price in local currency," so we cannot claim a coefficient tells us what guests pay.

3. **"Location alone" depends on how we measure location.** The data has a neighborhood label and latitude and longitude, so one R² number is not the effect of location.

4. **Neighbourhood is confounded with room type and size.** Entire homes are concentrated downtown, so we cannot claim a neighborhood or room type causes a price difference.

## What it finds

Linear regression on log nightly price, 3,693 priced June listings, scored by 5-fold cross-validation (full table in [docs/model_results.md](docs/model_results.md)):

| Predictors | Share of variation in log price explained (R²) |
|---|---|
| Neighbourhood alone | 0.13 |
| Latitude and longitude alone (cubic) | 0.09 |
| Room type alone | 0.33 |
| Neighbourhood + room type | 0.37 |
| Listing features, no location | 0.78 |
| Neighbourhood + room type + listing features | 0.81 |

- **Location alone explains about an eighth of the variation in price** (0.13 for the neighbourhood label). Measured as latitude and longitude it is 0.09, so "location alone" has no single value.
- **What a listing is explains much more than where it is.** Room type alone gets 0.33, and size and other listing features without any location get 0.78. Once those are in, neighbourhood adds only 3 percentage points (0.78 to 0.81).
- **Part of neighbourhood's own 0.13 overlaps with room type and size**, because entire homes cluster in some neighbourhoods. We cannot separate those effects, and none of this is causal.
- **Where it fails:** the largest errors are long-stay listings (minimum stay of 29 nights or more) priced far above the prediction; all 10 of the largest errors are of this kind, although long stays as a group are not biased on average. The table of the 10 biggest errors and a residual plot are in "Where the full model fails" in [docs/model_results.md](docs/model_results.md).
- **The fit does not carry over cleanly to September.** The full model scores 0.81 in June folds but 0.60 on the September snapshot. September prices are less spread out (SD of log price 0.75 against 0.90), and a few listings have very large errors; we did not find a single feature behind the drop. Treat the R² values as describing these two snapshots.

## How to run

You need Python 3.12 or newer (the pinned packages require it), `make` and `curl`.

```bash
git clone https://github.com/padmabellamkonda/ds5110-project-pricing.git
cd ds5110-project-pricing
make env    # create .venv and install the pinned requirements.txt
make data   # download the frozen snapshots into data/raw/ and verify them against MANIFEST.sha256
make audit  # data profile (docs/data_audit.md), then the validation rules (docs/validation_report.md)
make test   # unit tests: audit, validation rules, baseline pipeline and nested models
make parquet   # calendar files to Parquet in data/derived/
make calendar  # DuckDB summary of the calendar (window function): docs/calendar_summary.md
make model  # nested linear models: docs/model_results.md, metrics/models.json
```

`make data` is safe to re-run: it only downloads files that are missing, stops at the first failed download, and ends by checking every file's SHA-256. `make all` runs the data download, the audit, the SQLite load, the Parquet and DuckDB calendar steps, the tests, the baseline model, the nested models, the EDA figures and the site figures. 

`make audit` stops with exit code 1 if an **error** rule in `src/validate.py` is violated, and prints the rule, snapshot, number of bad rows and example ids. **Warn** rules are known problems in the scraped data (for example a placeholder `maximum_nights` of 2,147,483,647); they are counted in `docs/validation_report.md` and do not stop the build. `python3 src/validate.py --strict` makes them fail too.

# Team 

Roles by phase (from the project rotation):

| Student | Nov 17 to 23 | Nov 23 to Dec 7 | Dec 7 to 17 |
|---|---|---|---|
| Ehsanul | Data lead | Model lead | Delivery lead |
| Padma | Model lead | Delivery lead | Data lead |
| Sandeep | Delivery lead | Data lead | Model lead |

## Week of Nov 17 to 23 

| Student | Role | Contributions Summary | Links
|---|---|---|---|
| Ehsan | Data Lead | Verified Inside Airbnb Boston snapshots (`2026-06-15` and `2026-09-19`), validated SHA-256 checksums against `v0.1-data`, configured `.gitignore` and `data/` layout, and reviewed PR #1. | [PR #1 Review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/1), [Data Release v0.1-data](https://github.com/padmabellamkonda/ds5110-project-pricing/releases/tag/v0.1-data) |
| Padma | Model Lead | Added readme, answered what the data cannot answer, answered the proposal question, added contribution log to track, reviewed PRs | [PR #4 Review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/4), merged previous branch
| Sandeep | Delivery Lead | Built the repo skeleton: pinned `requirements.txt`, folder stubs for `sql/`, `src/`, `tests/` and `docs/`, and the Makefile `env` and `all` targets. Reviewed PR #1. Filled in the README run instructions, AI use statement, and attribution. | [PR #2](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/2), [commit 2043219](https://github.com/padmabellamkonda/ds5110-project-pricing/commit/2043219cfa69cf1018239f573c2bc47f813d9aa3), [PR #1 review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/1#pullrequestreview-5948488321) |

## Week of Nov 24 to Dec 03

| Student | Role | Contributions Summary | Links
|---|---|---|---|
| Ehsanul | Data Lead | Built reproducible data audit script (`src/audit.py`), wired `make audit` into `Makefile`, and generated `docs/data_audit.md` covering schema, missingness, price/spatial anomalies, and cross-snapshot drift (`2026-06-15` vs. `2026-09-19`). |  [PR #6](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/6), [PR #7 Review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/7)
| Padma | Delivery Lead | Built EDA script (`src/eda.py`) generating 6 price and spatial distribution figures, wired `eda` and `site` targets into `Makefile`, created the GitHub Pages site (`docs/index.md` and `docs/figures/1_price_distribution.png`), and updated the AI use statement in `README.md`. | [PR #6 Review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/6) [PR #7 Review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/7) |
| Sandeep | Data Lead (rotation) | Wrote the validation suite `src/validate.py`: 23 blocking error rules and 10 known-issue warnings per snapshot, with `make audit` stopping when an error rule fails. Added `tests/test_validate.py` (37 tests: every rule is broken on purpose and must fail with a clear message) and `pytest.ini`, and wired `validate` and `test` into the `Makefile`. Reviewed PR #6. | [PR #9](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/9), [commit 137a3ff](https://github.com/padmabellamkonda/ds5110-project-pricing/commit/137a3ff) |

## Week of Dec 4 to 9

| Student | Role | Contributions Summary | Links |
|---|---|---|---|
| Ehsanul | Model / Delivery Lead | Implemented the end-to-end baseline Ridge regression pipeline (`src/`) with in-pipeline imputation, generated initial evaluation metrics (`metrics/baseline.json`), and added pipeline tests (`tests/`). | [PR #8](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/8), [Commit ae27b04](https://github.com/padmabellamkonda/ds5110-project-pricing/commit/ae27b04) |
| Padma | Delivery / Data Lead | Updated `Makefile` targets and `README.md` documentation; verified data pipeline, GitHub Pages deployment, and prototype walkthrough deliverables; reviewed PR #8. | [Commit fb8e055](https://github.com/padmabellamkonda/ds5110-project-pricing/commit/fb8e055), [PR #8 Review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/8) |
| Sandeep | Data / Model Lead | Away from the team for most of this week, with no commits in this window. The validation suite written on Dec 2 (`src/validate.py` and `tests/test_validate.py`, see the previous week) was pushed and merged later, in the PR linked here. | [PR #9](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/9) |

## Week of Dec 10 to 17

| Student | Role | Contributions Summary | Links |
|---|---|---|---|
| Sandeep | Model Lead | Built `src/model.py`: seven nested linear models on log price (intercept, neighbourhood alone, latitude/longitude alone, room type alone, neighbourhood + room type, listing features without location, and all of them), scored by 5-fold cross-validation and on the September snapshot. Added `make model`, `tests/test_model.py` (7 tests), `docs/model_results.md` and `metrics/models.json`, and filled in "What it finds" and the site page. | [PR #9](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/9) |
| Padma | Data Lead | Added src/clean.py (vectorized cleaning and checked_merge, which checks the stated cardinality and row counts of every join), a separate hosts table in sql/schema.sql and the loader, calendar to Parquet (src/to_parquet.py) and a DuckDB summary with a window function (src/calendar_summary.py), 7 new tests, and the filled-in data card (data/README.md). Also added a 95% bootstrap interval for the main finding (src/interval.py, make interval, docs/interval.md, 7 tests): neighbourhood adds about 3 points of R², interval 1.9 to 4.0 points when resampling hosts. | PR #10, PR #__ |
| Sandeep | Model Lead | Built `src/model.py`: seven nested linear models on log price (intercept, neighborhood alone, latitude/longitude alone, room type alone, neighborhood + room type, listing features without location, and all together), scored by 5-fold cross-validation on June and on the September snapshot, with imputation fit inside each training fold. Added `make model` (also run by `make all` and `make site`), `tests/test_model.py` (10 tests), `docs/model_results.md`, `metrics/models.json` and the R² figure. Filled in "What it finds" in this README and "One finding" on the site page. Pushed the validation suite, rebased it onto current `main` and resolved the `Makefile` and `README.md` conflicts. Checked the merged result with `make all` (49 tests pass; all 46 error rules pass). Followed up on the review comments on PR #9 with residual diagnostics: a table of the 10 largest errors, a residual plot and a failure-mode section in `docs/model_results.md` (long-stay listings), approved by Ehsanul in PR #11. Reviewed PR #10 (approved after merging it with `main` and running `make all`) and left late reviews on PR #8 and PR #6, checking their numbers against the raw data. Opened PR #9, approved by Ehsanul and merged Dec 15. | [PR #9](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/9), [PR #11](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/11), [PR #10 review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/10#pullrequestreview-6360015776), [PR #8 review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/8#pullrequestreview-6360016061), [PR #6 review](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/6#pullrequestreview-6360016386) |
| Ehsanul | Delivery Lead (Dec 10 – Dec 17) | Reviewed and verified pull requests locally across the pipeline, including PR #9 (modeling & validation suite), PR #10 (data cleaning, SQLite `hosts` schema, Parquet/DuckDB outputs; 55 tests passing), and PR #11 (residual diagnostics & long-stay failure modes; 53 tests passing). Implemented the final checklist item on text features: added Model H (`name` TF-IDF fit inside each training fold) and `text_check` keyword pricing diagnostics in `src/model.py`, updated `docs/model_results.md`, `metrics/models.json`, and `docs/figures/2_model_r2.png`, and added 2 unit tests in `tests/test_model.py` (51 tests passing). | [PR #12](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/12) |

## Data

Inside Airbnb, Boston, https://insideairbnb.com/get-the-data/. Licensed CC BY 4.0. See data/README.md for the data card.

## Use of AI assistants

- **Claude Code (Anthropic):** used for the delivery work: drafting the repo skeleton, the Makefile targets and the README run instructions, and for checking the team repository's state on GitHub.
- **Claude Code (Anthropic):** Wk2 - used for the delivery work: helping put together eda.py, the Makefile targets, and the README run instructions. Also used to understand what changes to make to the Makefile.
- **Claude Code (Anthropic) & Gemini (Google):** Wk3 - used for the modeling and delivery work: drafting the baseline Ridge regression pipeline (`src/`), pipeline tests (`tests/`), and organizing the prototype walkthrough documentation and contribution log in `README.md`.
- **Claude Code (Anthropic):** Wk4 - used for the data lead work: drafting `src/clean.py`, the `hosts` table, `src/to_parquet.py`, `src/calendar_summary.py`, `tests/test_clean.py` and the data card, and testing `make all` in a fresh clone. I ran each step, checked the outputs against the data, and can explain every line.

## Attribution

Data: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Boston, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We downloaded the 2026-06-15 and 2026-09-19 snapshots and will clean and transform them; Inside Airbnb does not endorse this project.
| Ehsanul | Delivery Lead | Reviewed and verified pull requests locally across the pipeline, including PR #9 (modeling & validation suite), PR #10 (data cleaning, SQLite `hosts` schema, Parquet/DuckDB outputs; 55 tests passing), and PR #11 (residual diagnostics & long-stay failure modes; 53 tests passing). Implemented the final checklist item on text features: added Model H (`name` TF-IDF fit inside each training fold) and `text_check` keyword pricing diagnostics in `src/model.py`, updated `docs/model_results.md`, `metrics/models.json`, and `docs/figures/2_model_r2.png`, and added 2 unit tests in `tests/test_model.py` (51 tests passing). | [PR #12](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/12) |
