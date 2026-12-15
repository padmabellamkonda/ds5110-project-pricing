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

Linear regression on log nightly price, 3,693 priced June listings. Every listing is predicted by a model that never saw its host (5-fold cross-validation split by `host_id`, repeated 10 times), because 80% of listings share a host with another listing. The interval is a 95% bootstrap that resamples hosts. Full table, residual diagnostics and the shuffled-fold comparison are in [docs/model_results.md](docs/model_results.md).

| Predictors | R² (95% interval) |
|---|---|
| Neighbourhood alone | 0.05 (0.00 to 0.10) |
| Latitude and longitude alone (cubic) | 0.06 (0.00 to 0.11) |
| Room type alone | 0.32 (0.25 to 0.37) |
| Neighbourhood + room type | 0.33 (0.25 to 0.38) |
| Listing features, no location | 0.76 (0.71 to 0.80) |
| Neighbourhood + room type + listing features | 0.79 (0.74 to 0.82) |
| The same, plus the listing description text | 0.80 (0.76 to 0.84) |

- **Location alone explains very little of the variation in price:** about 5% for the neighbourhood label and 6% for latitude and longitude, and the neighbourhood interval reaches 0. Measured as a label or as coordinates it is small, so "location alone" has no single value.
- **What a listing is explains much more than where it is.** Room type alone gets 0.32, and size and other listing features without any location get 0.76. Once those are in, neighbourhood adds only 2.6 percentage points (interval 1.4 to 4.2).
- **Neighbourhood's own share overlaps with room type and size**, because entire homes cluster in some neighbourhoods. We cannot separate those effects, and none of this is causal.
- **The listing description helps a little:** +1.6 percentage points when added to the full model.
- **Splitting by host matters.** With shuffled folds, neighbourhood alone would have looked like 0.13, because a host's listings in the same neighbourhood are priced alike and end up on both sides of the split.
- **Where it fails:** the largest errors are long-stay listings (minimum stay of 29 nights or more) priced far above the prediction; all of the 10 largest errors are of this kind. See "Where the full model fails" in [docs/model_results.md](docs/model_results.md).
- **The fit does not carry over cleanly to September.** The full model scores 0.79 on June and 0.60 on the September snapshot. September prices are less spread out, and 96% of September listings have a host that is also in June, so that check is not host-independent either. Treat the R² values as describing these two snapshots.

## How to run

You need Python 3.12 or newer (the pinned packages require it), `make` and `curl`.

```bash
git clone https://github.com/padmabellamkonda/ds5110-project-pricing.git
cd ds5110-project-pricing
make env    # create .venv and install the pinned requirements.txt
make data   # download the frozen snapshots into data/raw/ and verify them against MANIFEST.sha256
make audit  # data profile (docs/data_audit.md), then the validation rules (docs/validation_report.md)
make test   # unit tests: audit, validation rules, baseline pipeline and nested models
make model  # nested linear models and diagnostics: docs/model_results.md, metrics/models.json
```

`make data` is safe to re-run: it only downloads files that are missing, stops at the first failed download, and ends by checking every file's SHA-256. `make all` runs the data download, the audit, the SQLite load, the tests, the baseline model, the nested models, the EDA figures and the site figures. 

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
| Sandeep | Model Lead | Built `src/model.py`: seven nested linear models on log price (intercept, neighbourhood alone, latitude/longitude alone, room type alone, neighbourhood + room type, listing features without location, and all together), scored by 5-fold cross-validation on June and on the September snapshot, with imputation fit inside each training fold. Added `make model` (also run by `make all` and `make site`), `tests/test_model.py` (15 tests), `docs/model_results.md`, `metrics/models.json` and the R² figure. Filled in "What it finds" in this README and "One finding" on the site page. Pushed the validation suite, rebased it onto current `main` and resolved the `Makefile` and `README.md` conflicts. Checked the merged result with `make all` (49 tests pass; all 46 error rules pass). Followed up on the review comments on PR #9: the cross-validation is now split by `host_id` (repeated with different fold assignments), the main numbers have host-resampled 95% intervals, `docs/model_results.md` lists the largest errors with a residual plot and the long-stay failure mode, and a description-text model was added. Opened PR #9, approved by Ehsanul and merged Dec 15. | [PR #9](https://github.com/padmabellamkonda/ds5110-project-pricing/pull/9) |
| Padma | Data Lead | Added src/clean.py (vectorized cleaning and checked_merge, which checks the stated cardinality and row counts of every join), a separate hosts table in sql/schema.sql and the loader, calendar to Parquet (src/to_parquet.py) and a DuckDB summary with a window function (src/calendar_summary.py), 7 new tests, and the filled-in data card (data/README.md). | [PR #10|(https://github.com/padmabellamkonda/ds5110-project-pricing/pull/10)

## Data

Inside Airbnb, Boston, https://insideairbnb.com/get-the-data/. Licensed CC BY 4.0. See data/README.md for the data card.

## Use of AI assistants

- **Claude Code (Anthropic):** used for the delivery work: drafting the repo skeleton, the Makefile targets and the README run instructions, and for checking the team repository's state on GitHub.
- **Claude Code (Anthropic):** Wk2 - used for the delivery work: helping put together eda.py, the Makefile targets, and the README run instructions. Also used to understand what changes to make to the Makefile.
- **Claude Code (Anthropic) & Gemini (Google):** Wk3 - used for the modeling and delivery work: drafting the baseline Ridge regression pipeline (`src/`), pipeline tests (`tests/`), and organizing the prototype walkthrough documentation and contribution log in `README.md`.

## Attribution

Data: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Boston, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We downloaded the 2026-06-15 and 2026-09-19 snapshots and will clean and transform them; Inside Airbnb does not endorse this project.
