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


def test_residual_diagnostics_finds_the_biggest_miss_and_long_stay_pattern():
    from src.model import residual_diagnostics

    df = make_listings()
    df["id"] = np.arange(len(df))
    df["price"] = np.exp(df["log_price"])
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


def test_residual_diagnostics_handles_data_with_no_long_stays():
    from src.model import residual_diagnostics

    df = make_listings(n=120)
    df["id"] = np.arange(len(df))
    df["price"] = np.exp(df["log_price"])
    df["minimum_nights"] = 2
    diag = residual_diagnostics(df, df["log_price"].to_numpy() + 0.1)
    assert diag["long_stay"]["n"] == 0
    assert diag["long_stay"]["mean_residual_log"] is None
    assert diag["top10_long_stay"] == 0


def test_out_of_fold_predictions_cover_every_listing_without_leaking():
    from src.model import out_of_fold_full_model

    df = make_listings()
    pred = out_of_fold_full_model(df)
    assert pred.shape == (len(df),) and np.isfinite(pred).all()
    # a model scored on listings it never saw cannot fit them perfectly
    assert np.abs(df["log_price"].to_numpy() - pred).max() > 0


def test_host_overlap_counts_repeat_hosts():
    from src.model import host_overlap

    june = pd.DataFrame({"host_id": [1, 1, 1, 2, 3]})
    sept = pd.DataFrame({"host_id": [1, 4]})
    out = host_overlap(june, sept)
    assert out["june_hosts"] == 3
    assert out["june_share_multi_listing_host"] == 0.6  # 3 of 5 listings share a host
    assert out["max_listings_per_host"] == 3
    assert out["sept_share_host_in_june"] == 0.5
