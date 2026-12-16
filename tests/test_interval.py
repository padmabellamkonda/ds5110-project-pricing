"""Tests for src/interval.py: the bootstrap interval for the main finding."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.interval import r2_hosts, r2_listings, r2_point, summarise

METRICS = Path("metrics/interval.json")


def small_data(n=300, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.normal(5, 1, size=n)
    good = y + rng.normal(0, 0.3, size=n)  # close to y
    poor = y + rng.normal(0, 0.9, size=n)  # far from y
    return y, {"F": poor, "G": good}


def test_r2_point_is_one_for_perfect_predictions_and_zero_for_the_mean():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_point(y, y) == 1.0
    assert abs(r2_point(y, np.full(4, y.mean()))) < 1e-12


def test_listing_bootstrap_gives_B_values_and_is_repeatable():
    y, preds = small_data()
    a = r2_listings(y, preds, np.random.default_rng(5110), B=200)
    b = r2_listings(y, preds, np.random.default_rng(5110), B=200)
    assert len(a["G"]) == 200
    assert not (a["G"] != b["G"]).any()


def test_listing_bootstrap_interval_contains_the_point_estimate():
    y, preds = small_data()
    boot = r2_listings(y, preds, np.random.default_rng(5110), B=500)
    s = summarise(r2_point(y, preds["G"]), boot["G"])
    assert s["lo"] < s["estimate"] < s["hi"]


def test_models_are_scored_on_the_same_resamples():
    # Two models with the same predictions must have a gain of exactly zero on every resample.
    y, preds = small_data()
    same = {"F": preds["G"], "G": preds["G"]}
    boot = r2_listings(y, same, np.random.default_rng(5110), B=100)
    assert not (boot["G"] - boot["F"] != 0).any()


def test_better_model_has_a_gain_interval_above_zero():
    y, preds = small_data()
    boot = r2_listings(y, preds, np.random.default_rng(5110), B=500)
    gain = summarise(r2_point(y, preds["G"]) - r2_point(y, preds["F"]), boot["G"] - boot["F"])
    assert gain["lo"] > 0


def test_host_bootstrap_is_wider_when_listings_of_a_host_move_together():
    rng = np.random.default_rng(3)
    n_hosts, per_host = 40, 10
    codes = np.repeat(np.arange(n_hosts), per_host)
    host_shift = rng.normal(0, 1, size=n_hosts)[codes]  # every listing of a host is off in the same way
    y = rng.normal(5, 1, size=len(codes))
    preds = {"G": y + host_shift}
    own = r2_hosts(y, preds, np.arange(len(codes)), np.random.default_rng(5110), B=300)  # one listing per host
    grouped = r2_hosts(y, preds, codes, np.random.default_rng(5110), B=300)
    assert grouped["G"].std() > own["G"].std()


@pytest.mark.skipif(not METRICS.exists(), reason="Run src/interval.py first")
def test_saved_intervals_are_ordered_and_the_gain_is_small():
    p = json.loads(METRICS.read_text(encoding="utf-8"))
    for snapshot in ("june_cv", "sept_holdout"):
        for how in ("listings", "hosts"):
            for row in p[snapshot][how].values():
                assert row["lo"] <= row["estimate"] <= row["hi"]
            gain = p[snapshot][how]["gain_G_minus_F"]
            assert 0 < gain["estimate"] < 0.10
