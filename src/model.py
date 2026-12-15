"""Nested linear models for the project question.

How much of the variation in log nightly price does location alone explain, and
what do room type and listing features add?  Every model is an ordinary linear
regression on log(price), fit on the same rows with the same folds.

Cross-validation is split by host (`host_id`), because most listings share a host
with another listing and one host's listings are often priced alike.  A shuffled
split is also run, to show how much that would have overstated the fit.  Intervals
come from resampling hosts, not listings.  `residual_diagnostics` lists the
listings the full model gets most wrong.

Outputs: metrics/models.json, docs/model_results.md,
reports/model/2_model_r2.png, reports/model/3_residuals.png.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

try:
    from src.train import load_clean_listings
except ImportError:
    from train import load_clean_listings

RAW_DIR = Path("data/raw")
METRICS_PATH = Path("metrics/models.json")
REPORT_PATH = Path("docs/model_results.md")
FIG_DIR = Path("reports/model")

JUNE = "2026-06-15"
SEPT = "2026-09-19"
SEED = 42
N_FOLDS = 5
N_REPEATS = 10  # repeat the cross-validation with different random fold assignments
N_BOOT = 1000
N_TEXT_COMPONENTS = 30
LONG_STAY_NIGHTS = 29  # a minimum stay at or above this is a month-or-longer rental

NEIGHBOURHOOD = ["neighbourhood_cleansed"]
ROOM = ["room_type"]
GEO = ["latitude", "longitude"]
SIZE = ["accommodates", "bedrooms", "bathrooms_parsed"]
OTHER_NUM = ["minimum_nights", "availability_365", "number_of_reviews", "review_scores_rating"]
OTHER_CAT = ["property_type"]
TEXT_COL = "description"

# name -> (numeric columns, categorical columns, cubic lat/lon, description text)
# Order matters: it is the order of the report.
MODELS = {
    "A. Intercept only": ([], [], False, False),
    "B. Neighbourhood alone": ([], NEIGHBOURHOOD, False, False),
    "C. Latitude and longitude alone (cubic)": (GEO, [], True, False),
    "D. Room type alone": ([], ROOM, False, False),
    "E. Neighbourhood + room type": ([], NEIGHBOURHOOD + ROOM, False, False),
    "F. Listing features, no location": (SIZE + OTHER_NUM, ROOM + OTHER_CAT, False, False),
    "G. Neighbourhood + room type + listing features": (
        SIZE + OTHER_NUM,
        NEIGHBOURHOOD + ROOM + OTHER_CAT,
        False,
        False,
    ),
    "H. Model G + description text": (
        SIZE + OTHER_NUM,
        NEIGHBOURHOOD + ROOM + OTHER_CAT,
        False,
        True,
    ),
}

# Differences the write-up quotes: (bigger model, smaller model) by letter.
CONTRASTS = [("E", "D"), ("G", "F"), ("H", "G")]


def letter(name: str) -> str:
    return name.split(".")[0]


def model_columns(num: list, cat: list, text: bool) -> list:
    return num + cat + ([TEXT_COL] if text else [])


def build_model(num_cols: list, cat_cols: list, geo_poly: bool = False, text: bool = False) -> Pipeline:
    """Linear regression with imputation fit inside the pipeline (no leakage)."""
    if not num_cols and not cat_cols and not text:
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
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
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
                            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5),
                        ),
                    ]
                ),
                cat_cols,
            )
        )
    if text:
        # TF-IDF and SVD are fit on the training fold only, like the imputers.
        transformers.append(
            (
                "txt",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(min_df=5, max_features=2000, stop_words="english")),
                        ("svd", TruncatedSVD(N_TEXT_COMPONENTS, random_state=SEED)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                TEXT_COL,
            )
        )
    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers)),
            ("model", LinearRegression()),
        ]
    )


def attach_descriptions(df: pd.DataFrame, snapshot: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Add the listing `description` (not stored in SQLite) from the raw snapshot file."""
    text = pd.read_csv(raw_dir / f"{snapshot}_listings.csv.gz", usecols=["id", TEXT_COL], low_memory=False)
    text = text.drop_duplicates("id")
    out = df.drop(columns=[TEXT_COL], errors="ignore").merge(text, on="id", how="left")
    out[TEXT_COL] = (
        out[TEXT_COL].fillna("").astype(str).map(lambda s: re.sub(r"<[^>]+>", " ", s))
    )
    return out


def host_splits(groups: np.ndarray, repeat: int = 0) -> list:
    """Folds in which every host's listings stay together."""
    cv = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + repeat)
    return list(cv.split(np.zeros(len(groups)), groups=groups))


def shuffled_splits(n: int, repeat: int = 0) -> list:
    """Folds that ignore the host (what the first version of this script used)."""
    return list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + repeat).split(np.zeros(n)))


def pooled_r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def out_of_fold(spec: tuple, X: pd.DataFrame, y: np.ndarray, splits: list):
    """Predict every row with a model that never saw it; also return per-fold R^2."""
    num, cat, poly, text = spec
    oof = np.empty(len(y))
    fold_r2 = []
    for train, test in splits:
        model = build_model(num, cat, poly, text).fit(X.iloc[train], y[train])
        oof[test] = model.predict(X.iloc[test])
        fold_r2.append(r2_score(y[test], oof[test]))
    return oof, fold_r2


def fit_all(june: pd.DataFrame, sept: pd.DataFrame):
    """Score every model.

    Returns (results, out-of-fold host-split predictions by letter). The predictions are
    a list with one array per repeat, each made by models that never saw that listing's host.
    The host-split R^2 is the mean over the repeats, because with only a few hundred hosts a
    single assignment of hosts to folds moves the small R^2 values noticeably.
    """
    y_june = june["log_price"].to_numpy()
    y_sept = sept["log_price"].to_numpy()
    groups = june["host_id"].to_numpy()
    host_folds = [host_splits(groups, r) for r in range(N_REPEATS)]
    shuf_folds = [shuffled_splits(len(june), r) for r in range(N_REPEATS)]

    results, oof_by_letter = {}, {}
    for name, spec in MODELS.items():
        num, cat, poly, text = spec
        cols = model_columns(num, cat, text)
        X_june = june[cols] if cols else june[["latitude"]]
        X_sept = sept[cols] if cols else sept[["latitude"]]

        host_runs = [out_of_fold(spec, X_june, y_june, sp) for sp in host_folds]
        shuf_runs = [out_of_fold(spec, X_june, y_june, sp) for sp in shuf_folds]
        host_r2 = [pooled_r2(y_june, oof) for oof, _ in host_runs]
        fold_r2 = [v for _, folds in host_runs for v in folds]
        model = build_model(num, cat, poly, text).fit(X_june, y_june)
        pred_sept = model.predict(X_sept)

        oof_by_letter[letter(name)] = [oof for oof, _ in host_runs]
        results[name] = {
            "n_predictors": len(cols),
            "r2_in_sample_june": round(float(r2_score(y_june, model.predict(X_june))), 4),
            "r2_host_cv": round(float(np.mean(host_r2)), 4),
            "r2_host_cv_across_repeats": [round(float(min(host_r2)), 4), round(float(max(host_r2)), 4)],
            "r2_host_cv_fold_sd": round(float(np.std(fold_r2, ddof=1)), 4),
            "r2_shuffled_cv": round(float(np.mean([pooled_r2(y_june, oof) for oof, _ in shuf_runs])), 4),
            "r2_sept_holdout": round(float(r2_score(y_sept, pred_sept)), 4),
            "rmse_log_sept_holdout": round(float(root_mean_squared_error(y_sept, pred_sept)), 4),
        }
    return results, oof_by_letter


def evaluate_models(june: pd.DataFrame, sept: pd.DataFrame) -> dict:
    return fit_all(june, sept)[0]


def host_bootstrap(y, groups, oof: dict, contrasts=CONTRASTS, n_boot=N_BOOT, seed=SEED) -> dict:
    """95% intervals for out-of-fold R^2 and for R^2 differences, resampling whole hosts.

    `oof` maps a model letter to a list of out-of-fold prediction arrays (one per repeat).
    The predictions are fixed; what varies is which hosts are in the data. Each resample
    scores every repeat and averages, the same way the point estimate is formed.
    """
    codes, hosts = pd.factorize(np.asarray(groups))
    n_hosts = len(hosts)
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)

    def weighted_r2(w, pred):
        ybar = (w * y).sum() / w.sum()
        return 1 - (w * (y - pred) ** 2).sum() / (w * (y - ybar) ** 2).sum()

    draws = {k: [] for k in oof}
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_hosts, n_hosts), minlength=n_hosts)
        w = counts[codes].astype(float)
        for k, preds in oof.items():
            draws[k].append(np.mean([weighted_r2(w, p) for p in preds]))
    draws = {k: np.array(v) for k, v in draws.items()}
    point = {k: float(np.mean([pooled_r2(y, p) for p in preds])) for k, preds in oof.items()}

    def interval(a):
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    out = {"r2": {k: interval(v) for k, v in draws.items()}, "difference": {}}
    for big, small in contrasts:
        if big in oof and small in oof:
            out["difference"][f"{big}-{small}"] = {
                "point": round(point[big] - point[small], 4),
                "interval": interval(draws[big] - draws[small]),
            }
    return out


def residual_diagnostics(june: pd.DataFrame, pred_log: np.ndarray, top: int = 10) -> dict:
    """Where the full model is most wrong, from out-of-fold (host-split) predictions."""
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
            "mean_residual_log": round(float(resid[long_stay].mean()), 3) if long_stay.any() else None,
            "mean_residual_log_other": round(float(resid[~long_stay].mean()), 3),
            "rmse_log": round(float(np.sqrt(sq[long_stay].mean())), 3) if long_stay.any() else None,
            "rmse_log_other": round(float(np.sqrt(sq[~long_stay].mean())), 3),
            "median_price": round(float(june["price"][long_stay].median()), 2) if long_stay.any() else None,
            "median_price_other": round(float(june["price"][~long_stay].median()), 2),
            "median_predicted": round(float(np.median(np.exp(pred_log[long_stay]))), 2) if long_stay.any() else None,
            "median_predicted_other": round(float(np.median(np.exp(pred_log[~long_stay]))), 2),
            "in_top_50_errors": int(long_stay[top50].sum()),
        },
        "residual": resid,
        "long_stay_mask": long_stay,
    }


def neighbourhood_prices(june: pd.DataFrame, min_listings: int = 30) -> list:
    """Median listed price per neighbourhood (descriptive, not adjusted)."""
    grp = june.groupby("neighbourhood_cleansed")["price"].agg(["median", "count"])
    grp = grp[grp["count"] >= min_listings].sort_values("median", ascending=False)
    return [
        {"neighbourhood": n, "median_price_usd": round(float(r["median"]), 2), "n": int(r["count"])}
        for n, r in grp.iterrows()
    ]


def summarise(results: dict, boot: dict) -> dict:
    """The few numbers the write-up quotes."""
    r2 = {letter(k): v["r2_host_cv"] for k, v in results.items()}
    shuf = {letter(k): v["r2_shuffled_cv"] for k, v in results.items()}
    diff = boot["difference"]
    return {
        "location_alone_neighbourhood_r2": r2["B"],
        "location_alone_neighbourhood_r2_shuffled": shuf["B"],
        "location_alone_latlon_r2": r2["C"],
        "room_type_alone_r2": r2["D"],
        "neighbourhood_plus_room_type_r2": r2["E"],
        "listing_features_no_location_r2": r2["F"],
        "full_model_r2": r2["G"],
        "full_model_r2_shuffled": shuf["G"],
        "text_model_r2": r2["H"],
        "neighbourhood_adds_to_room_type": diff["E-D"]["point"],
        "neighbourhood_adds_to_listing_features": diff["G-F"]["point"],
        "text_adds_to_full": diff["H-G"]["point"],
    }


def _num(x: float) -> str:
    text = f"{x:.2f}"
    return "0.00" if text == "-0.00" else text


def _ci(interval: list) -> str:
    return f"[{_num(interval[0])}, {_num(interval[1])}]"


def _zero_note(interval: list) -> str:
    """Words to add when an interval reaches 0, so it is not read as a real effect."""
    return "; the interval reaches 0, so this cannot be told apart from no effect" if interval[0] <= 0.005 else ""


def write_report(payload: dict) -> None:
    boot = payload["bootstrap"]
    rows = [
        "| Model | Predictors | R² split by host (95% interval) | R² shuffled folds | R² June→Sept |",
        "|---|---|---|---|---|",
    ]
    for name, m in payload["models"].items():
        rows.append(
            f"| {name} | {m['n_predictors']} | {m['r2_host_cv']:.3f} {_ci(boot['r2'][letter(name)])} | "
            f"{m['r2_shuffled_cv']:.3f} | {m['r2_sept_holdout']:.3f} |"
        )
    s = payload["summary"]
    d = boot["difference"]
    full = payload["models"]["G. Neighbourhood + room type + listing features"]
    diag = payload["diagnostics"]
    ls = diag["long_stay"]
    nb = payload["neighbourhood_median_price"]
    nb_rows = ["| Neighbourhood | Listings | Median listed price |", "|---|---|---|"]
    for r in nb[:5] + nb[-5:]:
        nb_rows.append(f"| {r['neighbourhood']} | {r['n']} | ${r['median_price_usd']:.0f} |")

    err_rows = [
        "| Listing id | Room type | Accommodates | Bedrooms | Minimum nights | Listed price | Predicted | Error (log points) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in diag["top_errors"]:
        beds = "" if r["bedrooms"] is None else f"{r['bedrooms']:g}"
        mn = "" if r["minimum_nights"] is None else f"{r['minimum_nights']:g}"
        acc = "" if r["accommodates"] is None else f"{r['accommodates']:g}"
        err_rows.append(
            f"| {r['id']} | {r['room_type']} | {acc} | {beds} | {mn} | "
            f"${r['price']:,.0f} | ${r['predicted_price']:,.0f} | {r['residual_log']:+.2f} |"
        )

    text = f"""# Model results

Generated by `src/model.py` (run by `make model`). Do not edit by hand.

Linear regression on log nightly price. Rows: {payload['n_june']:,} priced June listings
(2026-06-15) and {payload['n_sept']:,} priced September listings (2026-09-19) inside the Boston
bounding box.

**How R² is measured.** Every June listing is predicted by a model that never saw it. The folds are split
**by host** ({N_FOLDS} folds, repeated {N_REPEATS} times with different random fold assignments and averaged), because {payload['host_overlap']['june_share_multi_listing_host']:.0%} of June listings share a host with
another listing (one host has {payload['host_overlap']['max_listings_per_host']}) and a host's listings tend to be priced alike. The
interval is a 95% bootstrap that resamples hosts ({N_BOOT:,} resamples), so it reflects which hosts happen
to be in the data. "Shuffled folds" is the same model with folds that ignore the host, shown to
see how much that would overstate the fit. The last column fits on all of June and scores September.
Imputation, TF-IDF and the other preprocessing are fit inside each training fold.

{chr(10).join(rows)}

With only {payload['host_overlap']['june_hosts']:,} hosts, the small R² values move a little with how hosts are assigned to folds; across the
{N_REPEATS} repeats neighbourhood alone ranged from {payload['models']['B. Neighbourhood alone']['r2_host_cv_across_repeats'][0]:.2f} to {payload['models']['B. Neighbourhood alone']['r2_host_cv_across_repeats'][1]:.2f}.

## What the numbers say

- **Neighbourhood alone explains {s['location_alone_neighbourhood_r2']:.0%}** of the variation in log price
  (interval {_ci(boot['r2']['B'])}{_zero_note(boot['r2']['B'])}); with shuffled folds it would have looked like
  {s['location_alone_neighbourhood_r2_shuffled']:.0%}. Latitude and longitude alone, as a cubic surface, explain
  {s['location_alone_latlon_r2']:.0%}, so "location alone" is not one number: it depends on how location is measured,
  and on this data it is small either way.
- **Room type alone explains {s['room_type_alone_r2']:.0%}** ({_ci(boot['r2']['D'])}). Adding neighbourhood to it
  gets {s['neighbourhood_plus_room_type_r2']:.0%}, a gain of {d['E-D']['point'] * 100:.1f} percentage points
  (interval {_ci(d['E-D']['interval'])}{_zero_note(d['E-D']['interval'])}).
- **Listing features without any location explain {s['listing_features_no_location_r2']:.0%}** ({_ci(boot['r2']['F'])}).
  Adding neighbourhood on top lifts the model to {s['full_model_r2']:.0%}, a gain of
  {d['G-F']['point'] * 100:.1f} percentage points (interval {_ci(d['G-F']['interval'])}{_zero_note(d['G-F']['interval'])}). Part of what neighbourhood
  explains on its own overlaps with room type and size, which is the confounding described in the README.
- **Description text gives a small gain.** Model H adds {N_TEXT_COMPONENTS} components of the listing description
  (TF-IDF reduced by SVD) and changes R² by {d['H-G']['point'] * 100:+.1f} percentage points
  (interval {_ci(d['H-G']['interval'])}{_zero_note(d['H-G']['interval'])}).
- **The models do worse on September than on June** (full model R² {full['r2_host_cv']:.2f} split by host,
  {full['r2_sept_holdout']:.2f} on September; log-scale RMSE {full['rmse_log_sept_holdout']:.2f}). Splitting by host
  explains only part of that: with shuffled folds June looked like {s['full_model_r2_shuffled']:.2f}. September prices are less
  spread out (SD of log price {payload['log_price_sd']['sept']:.2f} against {payload['log_price_sd']['june']:.2f} in June), which
  lowers R² for the same error, and {payload['host_overlap']['sept_share_host_in_june']:.0%} of September listings have a host that is
  also in June, so the September check is not host-independent either. Treat R² as describing these snapshots, not a
  stable property of Boston.
- These are associations among listings in the snapshots. They are not causal effects and not what guests paid.

## Where the full model fails

Out-of-fold errors of model G on June, as log points (actual minus predicted; +1 means the listed price is about
2.7 times the prediction). Figure: `docs/figures/3_residuals.png`.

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


def write_figures(results: dict, boot: dict, diag: dict, pred_log: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    names = list(results)
    means = [results[n]["r2_host_cv"] for n in names]
    lows = [max(m - boot["r2"][letter(n)][0], 0) for n, m in zip(names, means)]
    highs = [max(boot["r2"][letter(n)][1] - m, 0) for n, m in zip(names, means)]
    labels = [n.split(". ", 1)[0] + ". " + n.split(". ", 1)[1].replace(" + ", "\n+ ") for n in names]

    fig, ax = plt.subplots(figsize=(9, 5.4))
    bars = ax.barh(range(len(names)), means, xerr=[lows, highs], color="#3b6ea5", capsize=3)
    ax.set_yticks(range(len(names)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("R² on log nightly price, folds split by host (June 2026 listings, 95% interval)")
    for bar, m, hi in zip(bars, means, highs):
        ax.text(max(m, 0) + hi + 0.015, bar.get_y() + bar.get_height() / 2, f"{max(m, 0):.2f}", va="center", fontsize=8)
    ax.set_title("How much of the variation in price each set of predictors explains")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "2_model_r2.png", dpi=150)
    plt.close(fig)

    resid, long_stay = diag["residual"], diag["long_stay_mask"]
    pred_usd = np.exp(pred_log)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(pred_usd[~long_stay], resid[~long_stay], s=8, alpha=0.4, color="#3b6ea5", label="Shorter minimum stay")
    ax.scatter(
        pred_usd[long_stay], resid[long_stay], s=14, alpha=0.8, color="#d9662b",
        label=f"Minimum stay {diag['long_stay']['min_nights']}+ nights",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Predicted nightly price (USD, log scale), out of fold")
    ax.set_ylabel("Actual minus predicted (log points)")
    ax.set_title("Where the full model is wrong (June 2026, folds split by host)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "3_residuals.png", dpi=150)
    plt.close(fig)


def run_models() -> dict:
    df = load_clean_listings()
    june = attach_descriptions(df[df["snapshot"] == JUNE].reset_index(drop=True), JUNE)
    sept = attach_descriptions(df[df["snapshot"] == SEPT].reset_index(drop=True), SEPT)

    results, oof = fit_all(june, sept)
    boot = host_bootstrap(june["log_price"].to_numpy(), june["host_id"].to_numpy(), oof)
    pred_g = np.mean(oof["G"], axis=0)  # each repeat's prediction is out-of-host; average them
    diag = residual_diagnostics(june, pred_g)
    host_counts = june["host_id"].map(june["host_id"].value_counts())

    payload = {
        "n_june": int(len(june)),
        "n_sept": int(len(sept)),
        "folds": N_FOLDS,
        "seed": SEED,
        "n_bootstrap": N_BOOT,
        "cv_repeats": N_REPEATS,
        "log_price_sd": {
            "june": round(float(june["log_price"].std()), 3),
            "sept": round(float(sept["log_price"].std()), 3),
        },
        "host_overlap": {
            "june_hosts": int(june["host_id"].nunique()),
            "june_share_multi_listing_host": round(float((host_counts > 1).mean()), 3),
            "max_listings_per_host": int(host_counts.max()),
            "sept_share_host_in_june": round(float(sept["host_id"].isin(june["host_id"]).mean()), 3),
        },
        "models": results,
        "bootstrap": boot,
        "summary": summarise(results, boot),
        "diagnostics": {k: v for k, v in diag.items() if k not in ("residual", "long_stay_mask")},
        "neighbourhood_median_price": neighbourhood_prices(june),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload)
    write_figures(results, boot, diag, pred_g)
    print(json.dumps({"models": results, "summary": payload["summary"]}, indent=2))
    return payload


if __name__ == "__main__":
    run_models()
