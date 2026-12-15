import gzip

import numpy as np
import pandas as pd
import pytest
import src.model as model_module
from src.model import (
    MODELS,
    attach_descriptions,
    build_model,
    evaluate_models,
    fit_all,
    host_bootstrap,
    host_splits,
    residual_diagnostics,
    shuffled_splits,
    summarise,
)

VOCAB = [f"word{i}" for i in range(150)]


@pytest.fixture(autouse=True)
def one_repeat(monkeypatch):
    """Keep the tests fast: one cross-validation repeat instead of ten."""
    monkeypatch.setattr(model_module, "N_REPEATS", 1)


def make_listings(n=400, seed=0):
    rng = np.random.default_rng(seed)
    nb = rng.choice(["Back Bay", "Dorchester", "Fenway", "Roxbury"], size=n)
    room = rng.choice(["Entire home/apt", "Private room"], size=n)
    acc = rng.integers(1, 7, size=n)
    effect = {"Back Bay": 0.6, "Dorchester": -0.4, "Fenway": 0.2, "Roxbury": -0.2}
    log_price = (
        4.5 + np.array([effect[x] for x in nb]) + 0.5 * (room == "Entire home/apt") + 0.1 * acc
        + rng.normal(0, 0.05, size=n)
    )
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "host_id": rng.integers(0, 60, size=n),
            "neighbourhood_cleansed": nb,
            "room_type": room,
            "property_type": "Entire rental unit",
            "accommodates": acc,
            "bedrooms": np.where(rng.random(n) < 0.2, np.nan, acc // 2 + 1.0),
            "bathrooms_parsed": 1.0,
            "minimum_nights": rng.integers(1, 30, size=n),
            "availability_365": rng.integers(0, 365, size=n),
            "number_of_reviews": rng.integers(0, 50, size=n),
            "review_scores_rating": np.where(rng.random(n) < 0.1, np.nan, 4.8),
            "latitude": 42.3 + rng.random(n) * 0.1,
            "longitude": -71.1 + rng.random(n) * 0.1,
            "description": [" ".join(rng.choice(VOCAB, size=12)) for _ in range(n)],
            "price": np.exp(log_price),
            "log_price": log_price,
        }
    )


def test_models_are_listed_in_the_report_order():
    letters = [name.split(".")[0] for name in MODELS]
    assert letters == list("ABCDEFGH")


def test_intercept_only_model_has_no_in_sample_r2():
    df = make_listings()
    res = evaluate_models(df, df)
    assert res["A. Intercept only"]["r2_in_sample_june"] == pytest.approx(0.0, abs=1e-9)


def test_nested_models_never_lose_fit_in_sample():
    """Adding predictors to a linear model cannot lower in-sample R^2."""
    df = make_listings()
    r = {k.split(".")[0]: v["r2_in_sample_june"] for k, v in evaluate_models(df, df).items()}
    assert r["A"] <= r["B"] + 1e-9
    assert r["B"] <= r["E"] + 1e-9
    assert r["D"] <= r["E"] + 1e-9
    assert r["E"] <= r["G"] + 1e-9
    assert r["F"] <= r["G"] + 1e-9
    assert r["G"] <= r["H"] + 1e-9


def test_neighbourhood_model_finds_a_pure_location_effect():
    df = make_listings()
    df["log_price"] = df["neighbourhood_cleansed"].map(
        {"Back Bay": 5.5, "Dorchester": 4.0, "Fenway": 4.8, "Roxbury": 4.4}
    )
    res = evaluate_models(df, df)
    assert res["B. Neighbourhood alone"]["r2_host_cv"] > 0.99
    assert res["D. Room type alone"]["r2_host_cv"] < 0.1


def test_unseen_neighbourhood_in_test_data_does_not_crash():
    df = make_listings()
    model = build_model([], ["neighbourhood_cleansed"])
    model.fit(df[["neighbourhood_cleansed"]], df["log_price"])
    new = pd.DataFrame({"neighbourhood_cleansed": ["Somewhere New"]})
    assert np.isfinite(model.predict(new)).all()


def test_missing_values_are_imputed_inside_the_pipeline():
    df = make_listings()
    num, cat, _, _ = MODELS["G. Neighbourhood + room type + listing features"]
    model = build_model(num, cat)
    model.fit(df[num + cat][:300], df["log_price"][:300])
    preds = model.predict(df[num + cat][300:])
    assert not np.isnan(preds).any()


def test_host_splits_keep_every_hosts_listings_together():
    groups = make_listings()["host_id"].to_numpy()
    seen = np.zeros(len(groups), dtype=int)
    for train, test in host_splits(groups):
        assert set(groups[train]).isdisjoint(groups[test])
        seen[test] += 1
    assert (seen == 1).all()  # every listing is in exactly one test fold


def test_shuffled_splits_can_put_one_host_on_both_sides():
    """This is the leak the host split removes."""
    groups = make_listings()["host_id"].to_numpy()
    train, test = shuffled_splits(len(groups))[0]
    assert set(groups[train]) & set(groups[test])


def test_different_repeats_assign_hosts_to_different_folds():
    groups = make_listings()["host_id"].to_numpy()
    a = host_splits(groups, 0)[0][1]
    b = host_splits(groups, 1)[0][1]
    assert not np.array_equal(a, b)


def test_text_model_handles_empty_descriptions():
    df = make_listings()
    df.loc[:30, "description"] = ""
    num, cat, poly, text = MODELS["H. Model G + description text"]
    assert text
    cols = num + cat + ["description"]
    model = build_model(num, cat, poly, text).fit(df[cols][:300], df["log_price"][:300])
    preds = model.predict(df[cols][300:])
    assert np.isfinite(preds).all()


def test_attach_descriptions_strips_html_and_fills_missing(tmp_path):
    raw = pd.DataFrame({"id": [1, 2], "description": ["Nice<br/>flat <b>here</b>", None]})
    with gzip.open(tmp_path / "2026-06-15_listings.csv.gz", "wt", encoding="utf-8") as f:
        raw.to_csv(f, index=False)
    listings = pd.DataFrame({"id": [1, 2, 3], "price": [100.0, 90.0, 80.0]})
    out = attach_descriptions(listings, "2026-06-15", raw_dir=tmp_path)
    assert "<" not in out.loc[0, "description"]
    assert "Nice" in out.loc[0, "description"] and "flat" in out.loc[0, "description"]
    assert out.loc[1, "description"] == "" and out.loc[2, "description"] == ""


def test_bootstrap_interval_contains_the_point_estimate_and_is_reproducible():
    df = make_listings()
    _, oof = fit_all(df, df)
    y, g = df["log_price"].to_numpy(), df["host_id"].to_numpy()
    a = host_bootstrap(y, g, oof, n_boot=60)
    b = host_bootstrap(y, g, oof, n_boot=60)
    assert a == b
    point = {k: float(np.mean([1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum() for p in v])) for k, v in oof.items()}
    for k, (lo, hi) in a["r2"].items():
        assert lo - 0.05 <= point[k] <= hi + 0.05
        assert lo <= hi
    assert set(a["difference"]) == {"E-D", "G-F", "H-G"}


def test_bootstrap_of_perfect_predictions_is_exactly_one():
    y = np.random.default_rng(1).normal(size=200)
    g = np.repeat(np.arange(40), 5)
    out = host_bootstrap(y, g, {"G": [y.copy()], "F": [y.copy()]}, contrasts=[("G", "F")], n_boot=40)
    assert out["r2"]["G"] == [1.0, 1.0]
    assert out["difference"]["G-F"]["interval"] == [0.0, 0.0]


def test_residual_diagnostics_finds_the_biggest_miss_and_long_stay_pattern():
    df = make_listings()
    df["minimum_nights"] = 5
    df.loc[[7, 8, 9], "minimum_nights"] = 90  # long stays
    pred = df["log_price"].to_numpy().copy()
    pred[7] -= 3.0  # the model badly under-predicts listing 7
    pred[8] -= 2.0
    diag = residual_diagnostics(df, pred)
    assert len(diag["top_errors"]) == 10
    assert diag["top_errors"][0]["id"] == 7 and diag["top_errors"][1]["id"] == 8
    errs = [abs(r["residual_log"]) for r in diag["top_errors"]]
    assert errs == sorted(errs, reverse=True)
    assert diag["top10_long_stay"] >= 2 and diag["top10_underpredicted"] >= 2
    assert diag["long_stay"]["n"] == 3
    assert diag["long_stay"]["share_of_sq_error"] > 0.9


def test_summary_reports_the_differences():
    df = make_listings()
    results, oof = fit_all(df, df)
    boot = host_bootstrap(df["log_price"].to_numpy(), df["host_id"].to_numpy(), oof, n_boot=30)
    s = summarise(results, boot)
    assert s["neighbourhood_adds_to_listing_features"] == boot["difference"]["G-F"]["point"]
    assert s["text_adds_to_full"] == boot["difference"]["H-G"]["point"]
    assert s["full_model_r2"] == results["G. Neighbourhood + room type + listing features"]["r2_host_cv"]
