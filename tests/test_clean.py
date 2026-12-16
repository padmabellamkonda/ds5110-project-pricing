"""Tests for src/clean.py (rows 3 and 4), the hosts table (row 6) and the calendar summary (row 7)."""
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.clean import HOST_COLS, checked_merge, clean_listings, split_hosts

DB_PATH = Path("data/processed/airbnb_boston.sqlite")
SUMMARY = Path("data/derived/calendar_summary.parquet")


def small_raw():
    return pd.DataFrame(
        {
            "id": [1, 2, 2, 3],
            "price": ["$100.00", "$1,250.50", "$1,250.50", None],
            "bathrooms_text": ["1 bath", "1.5 baths", "1.5 baths", None],
            "host_id": [10, 10, 10, 11],
            "host_is_superhost": ["t", "t", "t", "f"],
            "host_identity_verified": ["t", "t", "t", "f"],
            "host_listings_count": [2, 2, 2, 1],
        }
    )


def test_clean_listings_drops_duplicate_ids_and_parses_columns():
    out = clean_listings(small_raw(), "2026-06-15")
    assert not out["id"].duplicated().any()
    assert len(out) == 3
    assert out["price"].iloc[1] == 1250.5
    assert pd.isna(out["price"].iloc[2])
    assert out["bathrooms_parsed"].iloc[1] == 1.5
    assert not (out["snapshot"] != "2026-06-15").any()


def test_split_hosts_has_one_row_per_host():
    hosts = split_hosts(clean_listings(small_raw(), "2026-06-15"))
    assert len(hosts) == 2
    assert not hosts["host_id"].duplicated().any()
    assert set(HOST_COLS).issubset(hosts.columns)


def test_split_hosts_fails_when_a_host_has_different_facts():
    raw = small_raw()
    raw.loc[1, "host_is_superhost"] = "f"
    try:
        split_hosts(clean_listings(raw, "2026-06-15"))
        failed = False
    except AssertionError as err:
        failed = "different facts" in str(err)
    assert failed


def test_checked_merge_keeps_row_count_for_many_to_one():
    listings = clean_listings(small_raw(), "2026-06-15")
    hosts = split_hosts(listings)
    hosts = hosts.assign(n=hosts["host_listings_count"])[["host_id", "n"]]
    out = checked_merge(listings[["id", "host_id"]], hosts, on="host_id", expected="many_to_one")
    assert len(out) == len(listings)


def test_checked_merge_fails_when_the_stated_cardinality_is_wrong():
    left = pd.DataFrame({"k": [1, 2], "a": [1, 2]})
    right = pd.DataFrame({"k": [1, 1], "b": [1, 2]})  # key 1 appears twice on the right
    try:
        checked_merge(left, right, on="k", expected="one_to_one")
        failed = False
    except pd.errors.MergeError:
        failed = True
    assert failed


@pytest.mark.skipif(not DB_PATH.exists(), reason="Run src/load_sqlite.py first")
def test_every_listing_has_a_host_row():
    with sqlite3.connect(DB_PATH) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "hosts" in tables
        orphans = conn.execute(
            """
            SELECT COUNT(*) FROM listings l
            LEFT JOIN hosts h ON l.snapshot = h.snapshot AND l.host_id = h.host_id
            WHERE h.host_id IS NULL
            """
        ).fetchone()[0]
        assert orphans == 0
        n_listings, n_hosts = conn.execute(
            "SELECT (SELECT COUNT(*) FROM listings), (SELECT COUNT(*) FROM hosts)"
        ).fetchone()
        assert 0 < n_hosts < n_listings  # many listings share one host


@pytest.mark.skipif(not SUMMARY.exists(), reason="Run src/calendar_summary.py first")
def test_calendar_summary_is_one_row_per_listing_and_snapshot():
    s = pd.read_parquet(SUMMARY)
    assert not s.duplicated(subset=["snapshot", "listing_id"]).any()
    assert not (s["days_available"] > s["n_days"]).any()
    assert not (s["n_changes"] < 0).any()
