"""Nested linear models for the project question.

How much of the variation in log nightly price does location alone explain, and
what do room type and listing features add?  Every model is an ordinary linear
regression on log(price), fit on the same rows with the same folds.

Outputs: metrics/models.json, docs/model_results.md, reports/model/2_model_r2.png,
reports/model/3_residuals.png.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

try:
    from src.train import load_clean_listings
except ImportError:
    from train import load_clean_listings

METRICS_PATH = Path("metrics/models.json")
REPORT_PATH = Path("docs/model_results.md")
FIG_DIR = Path("reports/model")

JUNE = "2026-06-15"
SEPT = "2026-09-19"
SEED = 42
N_FOLDS = 5
LONG_STAY_NIGHTS = 29  # a minimum stay at or above this is a month-or-longer rental

NEIGHBOURHOOD = ["neighbourhood_cleansed"]
ROOM = ["room_type"]
GEO = ["latitude", "longitude"]
SIZE = ["accommodates", "bedrooms", "bathrooms_parsed"]
OTHER_NUM = ["minimum_nights", "availability_365",
             "number_of_reviews", "review_scores_rating"]
OTHER_CAT = ["property_type"]
TEXT = ["description"]

TEXT_KEYWORDS = ("luxury", "renovated", "waterfront", "parking",
                 "monthly", "corporate", "furnished", "studio")

# name -> (numeric columns, categorical columns, use polynomial lat/lon, text columns)
# Order matters: it is the order of the report.
MODELS = {
    "A. Intercept only": ([], [], False, []),
    "B. Neighbourhood alone": ([], NEIGHBOURHOOD, False, []),
    "C. Latitude and longitude alone (cubic)": (GEO, [], True, []),
    "D. Room type alone": ([], ROOM, False, []),
    "E. Neighbourhood + room type": ([], NEIGHBOURHOOD + ROOM, False, []),
    "F. Listing features, no location": (SIZE + OTHER_NUM, ROOM + OTHER_CAT, False, []),
    "G. Neighbourhood + room type + listing features": (
        SIZE + OTHER_NUM,
        NEIGHBOURHOOD + ROOM + OTHER_CAT,
        False,
        [],
    ),
    "H. Full model + listing description text": (
        SIZE + OTHER_NUM,
        NEIGHBOURHOOD + ROOM + OTHER_CAT,
        False,
        TEXT,
    ),
}


def _fill_text_series(x):
    return pd.Series(np.asarray(x).ravel()).fillna("").astype(str).to_numpy()


def text_check(june: pd.DataFrame) -> dict:
    """Unadjusted summary of listing description length and keyword presence in June."""
    names = june["description"] if "description" in june.columns else pd.Series([""] * len(june), index=june.index)
    missing_mask = names.isna() | (names.astype(str).str.strip() == "")
    titles = names.fillna("").astype(str).str.lower()
    word_counts = titles.apply(lambda s: len(re.findall(r"\b\w+\b", s)))

    keywords = []
    for kw in TEXT_KEYWORDS:
        has_kw = titles.str.contains(rf"\b{re.escape(kw)}\b", regex=True)
        n_kw = int(has_kw.sum())
        med_with = float(june.loc[has_kw, "price"].median()) if n_kw > 0 else float("nan")
        med_without = float(june.loc[~has_kw, "price"].median()) if (~has_kw).sum() > 0 else float("nan")
        keywords.append(
            {
                "keyword": kw,
                "count": n_kw,
                "share": round(float(has_kw.mean()), 3),
                "median_price_with": None if np.isnan(med_with) else round(med_with, 2),
                "median_price_without": None if np.isnan(med_without) else round(med_without, 2),
            }
        )

    return {
        "mean_words": round(float(word_counts.mean()), 2),
        "missing_share": round(float(missing_mask.mean()), 4),
        "overall_median_price_usd": round(float(june["price"].median()), 2),
        "keywords": keywords,
    }


def build_model(
    num_cols: list,
    cat_cols: list,
    geo_poly: bool = False,
    text_cols: list | None = None,
) -> Pipeline:
    """Linear regression with imputation and TF-IDF fit inside the pipeline (no leakage)."""
    text_cols = text_cols or []
    if not num_cols and not cat_cols and not text_cols:
        return Pipeline([("model", DummyRegressor(strategy="mean"))])

    transformers = []
    if geo_poly:
        transformers.append(
            (
                "geo",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                        ("scaler2", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    elif num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(
                            strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist", min_frequency=5),
                        ),
                    ]
                ),
                cat_cols,
            )
        )
    if text_cols:
        transformers.append(
            (
                "text",
                Pipeline(
                    [
                        ("fillna", FunctionTransformer(
                            _fill_text_series, validate=False)),
                        ("tfidf", TfidfVectorizer(
                            max_features=100, stop_words="english", min_df=3)),
                    ]
                ),
                text_cols,
            )
        )
    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers)),
            ("model", LinearRegression()),
        ]
    )


def evaluate_models(june: pd.DataFrame, sept: pd.DataFrame) -> dict:
    """In-sample, 5-fold cross-validated, and June-to-September R^2 for each model."""
    y_june = june["log_price"].to_numpy()
    y_sept = sept["log_price"].to_numpy()
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    out = {}
    for name, (num, cat, poly, txt) in MODELS.items():
        cols = num + cat + txt
        X_june = june[cols] if cols else june[["latitude"]]
        X_sept = sept[cols] if cols else sept[["latitude"]]

        model = build_model(num, cat, poly, txt)
        folds = cross_val_score(model, X_june, y_june, cv=cv, scoring="r2")
        model.fit(X_june, y_june)
        out[name] = {
            "n_predictors": len(cols),
            "r2_in_sample_june": round(float(r2_score(y_june, model.predict(X_june))), 4),
            "r2_cv_mean": round(float(folds.mean()), 4),
            "r2_cv_sd": round(float(folds.std(ddof=1)), 4),
            "r2_sept_holdout": round(float(r2_score(y_sept, model.predict(X_sept))), 4),
            "rmse_log_sept_holdout": round(float(root_mean_squared_error(y_sept, model.predict(X_sept))), 4),
        }
    return out


def residual_diagnostics(june: pd.DataFrame, pred_log: np.ndarray, top: int = 10) -> dict:
    """Where the full model is most wrong, from out-of-fold predictions on June."""
    y = june["log_price"].to_numpy()
    resid = y - pred_log
    sq = resid**2
    order = np.argsort(-np.abs(resid))
    n = len(y)
    long_stay = (june["minimum_nights"] >= LONG_STAY_NIGHTS).to_numpy()

    def nan_to_none(v):
        return None if pd.isna(v) else float(v)

    rows = []
    for i in order[:top]:
        r = june.iloc[i]
        rows.append(
            {
                "id": int(r["id"]),
                "room_type": r["room_type"],
                "accommodates": nan_to_none(r["accommodates"]),
                "bedrooms": nan_to_none(r["bedrooms"]),
                "minimum_nights": nan_to_none(r["minimum_nights"]),
                "price": round(float(r["price"]), 2),
                "predicted_price": round(float(np.exp(pred_log[i])), 2),
                "residual_log": round(float(resid[i]), 2),
            }
        )
    top50 = order[:50]
    has_long = bool(long_stay.any())
    return {
        "top_errors": rows,
        "top10_long_stay": int(long_stay[order[:top]].sum()),
        "top10_underpredicted": int((resid[order[:top]] > 0).sum()),
        "share_sq_error_top_1pct": round(float(sq[order[: max(1, n // 100)]].sum() / sq.sum()), 3),
        "share_sq_error_top_5pct": round(float(sq[order[: max(1, n // 20)]].sum() / sq.sum()), 3),
        "long_stay": {
            "min_nights": LONG_STAY_NIGHTS,
            "n": int(long_stay.sum()),
            "share_of_listings": round(float(long_stay.mean()), 3),
            "share_of_sq_error": round(float(sq[long_stay].sum() / sq.sum()), 3),
            "mean_residual_log": round(float(resid[long_stay].mean()), 3) if has_long else None,
            "mean_residual_log_other": round(float(resid[~long_stay].mean()), 3),
            "rmse_log": round(float(np.sqrt(sq[long_stay].mean())), 3) if has_long else None,
            "rmse_log_other": round(float(np.sqrt(sq[~long_stay].mean())), 3),
            "median_price": round(float(june["price"][long_stay].median()), 2) if has_long else None,
            "median_price_other": round(float(june["price"][~long_stay].median()), 2),
            "median_predicted": round(float(np.median(np.exp(pred_log[long_stay]))), 2) if has_long else None,
            "median_predicted_other": round(float(np.median(np.exp(pred_log[~long_stay]))), 2),
            "in_top_50_errors": int(long_stay[top50].sum()),
        },
        "residual": resid,
        "long_stay_mask": long_stay,
    }


def out_of_fold_full_model(june: pd.DataFrame) -> np.ndarray:
    """Predict every June listing with a model that did not see it (same folds as the CV)."""
    num, cat, poly, _ = MODELS["G. Neighbourhood + room type + listing features"]
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return cross_val_predict(build_model(num, cat, poly), june[num + cat], june["log_price"].to_numpy(), cv=cv)


def neighbourhood_prices(june: pd.DataFrame, min_listings: int = 30) -> list:
    """Median listed price per neighbourhood (descriptive, not adjusted)."""
    grp = june.groupby("neighbourhood_cleansed")[
        "price"].agg(["median", "count"])
    grp = grp[grp["count"] >= min_listings].sort_values(
        "median", ascending=False)
    return [
        {"neighbourhood": n, "median_price_usd": round(
            float(r["median"]), 2), "n": int(r["count"])}
        for n, r in grp.iterrows()
    ]


def summarise(results: dict) -> dict:
    """The few numbers the write-up quotes."""
    cv = {k.split(".")[0]: v["r2_cv_mean"] for k, v in results.items()}
    return {
        "location_alone_neighbourhood_r2": cv["B"],
        "location_alone_latlon_r2": cv["C"],
        "room_type_alone_r2": cv["D"],
        "neighbourhood_plus_room_type_r2": cv["E"],
        "listing_features_no_location_r2": cv["F"],
        "full_model_r2": cv["G"],
        "full_plus_text_r2": cv["H"],
        "neighbourhood_adds_to_room_type": round(cv["E"] - cv["D"], 4),
        "neighbourhood_adds_to_listing_features": round(cv["G"] - cv["F"], 4),
        "text_adds_to_full_model": round(cv["H"] - cv["G"], 4),
    }


def write_report(payload: dict) -> None:
    rows = [
        "| Model | Predictors | R² in sample (June) | R² 5-fold CV (June) | R² June→Sept |",
        "|---|---|---|---|---|",
    ]
    for name, m in payload["models"].items():
        rows.append(
            f"| {name} | {m['n_predictors']} | {m['r2_in_sample_june']:.3f} | "
            f"{m['r2_cv_mean']:.3f} ± {m['r2_cv_sd']:.3f} | {m['r2_sept_holdout']:.3f} |"
        )
    s = payload["summary"]
    full = payload["models"]["G. Neighbourhood + room type + listing features"]
    diag = payload["diagnostics"]
    ls = diag["long_stay"]
    tc = payload["text_check"]
    kw_rows = [
        "| Keyword | Listings | Share | Median price (with) | Median price (without) |",
        "|---|---|---|---|---|",
    ]
    for kw in tc["keywords"]:
        with_str = "N/A" if kw["median_price_with"] is None else f"${kw['median_price_with']:,.0f}"
        without_str = "N/A" if kw["median_price_without"] is None else f"${kw['median_price_without']:,.0f}"
        kw_rows.append(
            f"| `{kw['keyword']}` | {kw['count']:,} | {kw['share']:.1%} | {with_str} | {without_str} |"
        )

    err_rows = [
        "| Listing id | Room type | Accommodates | Bedrooms | Minimum nights | Listed price | Predicted | Error (log points) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in diag["top_errors"]:
        def show(v):
            return "" if v is None else f"{v:g}"
        err_rows.append(
            f"| {r['id']} | {r['room_type']} | {show(r['accommodates'])} | {show(r['bedrooms'])} | {show(r['minimum_nights'])} | "
            f"${r['price']:,.0f} | ${r['predicted_price']:,.0f} | {r['residual_log']:+.2f} |"
        )
    nb = payload["neighbourhood_median_price"]
    nb_rows = [
        "| Neighbourhood | Listings | Median listed price |", "|---|---|---|"]
    for r in nb[:5] + nb[-5:]:
        nb_rows.append(
            f"| {r['neighbourhood']} | {r['n']} | ${r['median_price_usd']:.0f} |")

    text = f"""# Model results

Generated by `src/model.py` (run by `make model`). Do not edit by hand.

Linear regression on log nightly price. Rows: {payload['n_june']:,} priced June listings
(2026-06-15) and {payload['n_sept']:,} priced September listings (2026-09-19) inside the Boston
bounding box. R² is **out-of-sample** unless marked "in sample": the CV column is the mean ± standard
deviation over {N_FOLDS} shuffled folds of the June listings, and the last column fits on all of June and
scores September. Imputation and TF-IDF vocabulary are fit inside each training fold.

{chr(10).join(rows)}

## What the numbers say

- **Neighbourhood alone explains {s['location_alone_neighbourhood_r2']:.0%}** of the variation in log price
  (cross-validated). Latitude and longitude alone, as a cubic surface, explain
  {s['location_alone_latlon_r2']:.0%}, so "location alone" is not one number: it depends on how location is measured.
- **Room type alone explains {s['room_type_alone_r2']:.0%}.** Adding neighbourhood to room type gets
  {s['neighbourhood_plus_room_type_r2']:.0%}.
- **Listing features without any location explain {s['listing_features_no_location_r2']:.0%}.** Adding neighbourhood on top of
  them lifts the model to {s['full_model_r2']:.0%}, a gain of {s['neighbourhood_adds_to_listing_features'] * 100:.0f} percentage points.
  Part of what neighbourhood explains on its own overlaps with room type and size, which is the confounding
  described in the README.
- **Listing description text (`name`, top 100 TF-IDF terms) changes 5-fold CV R² by {s['text_adds_to_full_model'] * 100:+.1f} percentage points**
  ({s['full_model_r2']:.3f} to {s['full_plus_text_r2']:.3f}).
- **The models do worse on September than on June folds** (full model R² {full['r2_cv_mean']:.2f} in June folds, {full['r2_sept_holdout']:.2f}
  on September; log-scale RMSE {full['rmse_log_sept_holdout']:.2f}). September prices are less spread out
  (SD of log price {payload['log_price_sd']['sept']:.2f} against {payload['log_price_sd']['june']:.2f} in June), which lowers R²
  for the same error, and a few listings with very large errors also pull it down. We did not find one
  feature that accounts for it. Treat R² as describing these snapshots, not a stable property of Boston.
- These are associations among listings in the snapshots. They are not causal effects and not what guests paid.

## Listing description text check (June, unadjusted)

Average listing description length is {tc['mean_words']:.1f} words (missing: {tc['missing_share']:.1%}; overall June median price: ${tc['overall_median_price_usd']:,.0f}).

{chr(10).join(kw_rows)}

## Where the full model fails

Out-of-fold errors of model G on June, as log points (actual minus predicted; +1 means the listed price is about
2.7 times the prediction). The predictions come from the same {N_FOLDS} shuffled folds as the CV column above, which
do not keep a host's listings together. Figure: `docs/figures/3_residuals.png`.

{chr(10).join(err_rows)}

- **The worst errors are long stays.** {diag['top10_long_stay']} of the 10 largest errors, and {ls['in_top_50_errors']} of the 50
  largest, are listings with a minimum stay of {ls['min_nights']} nights or more. Long stays are common, though:
  {ls['share_of_listings']:.0%} of June listings, and they account for {ls['share_of_sq_error']:.0%} of the squared error.
  Their typical error is larger (RMSE {ls['rmse_log']:.2f} log points, against {ls['rmse_log_other']:.2f} for the rest), but the
  model is not biased for them on average (mean error {ls['mean_residual_log']:+.2f}, against {ls['mean_residual_log_other']:+.2f}).
- **The big misses all go the same way.** {diag['top10_underpredicted']} of the 10 largest errors are listings priced
  **above** the prediction. The model predicts a median of ${ls['median_predicted']:,.0f} for long stays, against
  ${ls['median_predicted_other']:,.0f} for the rest, while their median listed price is ${ls['median_price']:,.0f} against
  ${ls['median_price_other']:,.0f}. The misses are the long-stay listings that are not priced low.
- The worst 1% of listings cause {diag['share_sq_error_top_1pct']:.0%} of the squared error and the worst 5% cause
  {diag['share_sq_error_top_5pct']:.0%}, so a few listings drive the gap between R² and a perfect fit.
- We have not checked why long-stay prices behave this way. One possibility is that some are monthly or
  placeholder rates rather than nightly prices; that is a guess and not something the data shows.

## Neighbourhood medians (June, at least 30 listings, unadjusted)

{chr(10).join(nb_rows)}
"""
    REPORT_PATH.write_text(text, encoding="utf-8")


def write_figure(results: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results)
    means = [results[n]["r2_cv_mean"] for n in names]
    sds = [results[n]["r2_cv_sd"] for n in names]
    labels = [n.split(". ", 1)[0] + ". " + n.split(". ", 1)
              [1].replace(" + ", "\n+ ") for n in names]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.barh(range(len(names)), means, xerr=sds,
                   color="#3b6ea5", capsize=3)
    ax.set_yticks(range(len(names)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "Cross-validated R² on log nightly price (June 2026 listings)")
    for bar, m, sd in zip(bars, means, sds):
        label = f"{max(m, 0):.2f}"
        ax.text(max(m, 0) + sd + 0.015, bar.get_y() +
                bar.get_height() / 2, label, va="center", fontsize=8)
    ax.set_title(
        "How much of the variation in price each set of predictors explains")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "2_model_r2.png", dpi=150)
    plt.close(fig)


def write_residual_figure(diag: dict, pred_log: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    resid, long_stay = diag["residual"], diag["long_stay_mask"]
    pred_usd = np.exp(pred_log)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(pred_usd[~long_stay], resid[~long_stay], s=8,
               alpha=0.4, color="#3b6ea5", label="Shorter minimum stay")
    ax.scatter(
        pred_usd[long_stay], resid[long_stay], s=14, alpha=0.8, color="#d9662b",
        label=f"Minimum stay {diag['long_stay']['min_nights']}+ nights",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Predicted nightly price (USD, log scale), out of fold")
    ax.set_ylabel("Actual minus predicted (log points)")
    ax.set_title("Where the full model is wrong (June 2026, out-of-fold)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "3_residuals.png", dpi=150)
    plt.close(fig)


def run_models() -> dict:
    df = load_clean_listings()
    june = df[df["snapshot"] == JUNE].reset_index(drop=True)
    sept = df[df["snapshot"] == SEPT].reset_index(drop=True)

    results = evaluate_models(june, sept)
    pred_full = out_of_fold_full_model(june)
    diag = residual_diagnostics(june, pred_full)
    payload = {
        "n_june": int(len(june)),
        "n_sept": int(len(sept)),
        "folds": N_FOLDS,
        "seed": SEED,
        "log_price_sd": {
            "june": round(float(june["log_price"].std()), 3),
            "sept": round(float(sept["log_price"].std()), 3),
        },
        "models": results,
        "summary": summarise(results),
        "text_check": text_check(june),
        "diagnostics": {k: v for k, v in diag.items() if k not in ("residual", "long_stay_mask")},
        "neighbourhood_median_price": neighbourhood_prices(june),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload)
    write_figure(results)
    write_residual_figure(diag, pred_full)
    print(json.dumps(
        {"models": results, "summary": payload["summary"]}, indent=2))
    return payload


if __name__ == "__main__":
    run_models()
