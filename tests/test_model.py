import numpy as np
import pandas as pd
import pytest
from src.model import MODELS, build_model, evaluate_models, summarise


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
    df = pd.DataFrame(
        {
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
            "log_price": log_price,
        }
    )
    return df


def test_models_are_listed_in_the_report_order():
    letters = [name.split(".")[0] for name in MODELS]
    assert letters == list("ABCDEFG")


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


def test_neighbourhood_model_finds_a_pure_location_effect():
    df = make_listings()
    df["log_price"] = df["neighbourhood_cleansed"].map(
        {"Back Bay": 5.5, "Dorchester": 4.0, "Fenway": 4.8, "Roxbury": 4.4}
    )
    res = evaluate_models(df, df)
    assert res["B. Neighbourhood alone"]["r2_cv_mean"] > 0.99
    assert res["D. Room type alone"]["r2_cv_mean"] < 0.1


def test_unseen_neighbourhood_in_test_data_does_not_crash():
    df = make_listings()
    model = build_model([], ["neighbourhood_cleansed"])
    model.fit(df[["neighbourhood_cleansed"]], df["log_price"])
    new = pd.DataFrame({"neighbourhood_cleansed": ["Somewhere New"]})
    assert np.isfinite(model.predict(new)).all()


def test_missing_values_are_imputed_inside_the_pipeline():
    df = make_listings()
    num, cat, _ = MODELS["G. Neighbourhood + room type + listing features"]
    model = build_model(num, cat)
    model.fit(df[num + cat][:300], df["log_price"][:300])
    preds = model.predict(df[num + cat][300:])
    assert not np.isnan(preds).any()


def test_summary_reports_the_increments():
    df = make_listings()
    s = summarise(evaluate_models(df, df))
    assert s["neighbourhood_adds_to_room_type"] == pytest.approx(
        s["neighbourhood_plus_room_type_r2"] - s["room_type_alone_r2"], abs=1e-3
    )
