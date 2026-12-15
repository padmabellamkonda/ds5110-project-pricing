"""Tests for src/validate.py.

Each rule gets a test that breaks exactly that rule on a small clean snapshot and
checks that validation fails with a message a person can act on.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

import validate
from validate import ERROR, WARN, ValidationError

DATE = "2026-09-19"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def make_snapshot(date: str = DATE) -> validate.Snapshot:
    """Four listings, one year of calendar each, three reviews. Passes every rule."""
    listings = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "host_id": [10, 10, 11, 12],
        "price": ["$100.00", "$1,250.00", "$80.50", None],
        "neighbourhood_cleansed": ["Dorchester", "Back Bay", "Dorchester", "Fenway"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Private room"],
        "accommodates": [4, 6, 2, 1],
        "bedrooms": [2, 3, 1, 1],
        "latitude": [42.30, 42.35, 42.29, 42.34],
        "longitude": [-71.06, -71.08, -71.05, -71.10],
        "minimum_nights": [1, 2, 30, 1],
        "maximum_nights": [365, 365, 365, 365],
        "last_scraped": [date] * 4,
        "host_since": ["2015-01-01"] * 4,
        "bathrooms": [1.0, 2.0, 1.0, 1.0],
    })
    start = pd.Timestamp(date)
    days = [(start + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(365)]
    calendar = pd.DataFrame({
        "listing_id": [i for i in listings["id"] for _ in days],
        "date": days * len(listings),
        "available": ["t", "f"] * (365 * len(listings) // 2) + ["t"] * (365 * len(listings) % 2),
    })
    reviews = pd.DataFrame({
        "id": [100, 101, 102],
        "listing_id": [1, 1, 2],
        "date": ["2025-01-05", "2026-03-01", "2026-05-20"],
    })
    return validate.Snapshot(date, listings, calendar, reviews,
                             {"Dorchester", "Back Bay", "Fenway", "Harbor Islands"})


def result(results, rule):
    return next(r for r in results if r.rule == rule)


def run(snap):
    return validate.validate_snapshot(snap)


def test_clean_snapshot_passes_every_rule():
    results = run(make_snapshot())
    assert all(r.ok for r in results), [r.message() for r in results if not r.ok]
    validate.raise_on_failure(results, strict=True)


def break_price_format(s): s.listings.loc[0, "price"] = "100 USD"
def break_price_zero(s): s.listings.loc[0, "price"] = "$0.00"
def break_price_ceiling(s): s.listings.loc[0, "price"] = "$25,000.00"
def break_price_missing(s): s.listings.loc[0:2, "price"] = None
def break_duplicate_id(s): s.listings.loc[1, "id"] = 1
def break_host_id(s): s.listings.loc[0, "host_id"] = None
def break_room_type(s): s.listings.loc[0, "room_type"] = "Castle"
def break_neighbourhood(s): s.listings.loc[0, "neighbourhood_cleansed"] = "Atlantis"
def break_coordinates(s): s.listings.loc[0, "latitude"] = 51.5
def break_accommodates(s): s.listings.loc[0, "accommodates"] = 0
def break_last_scraped(s): s.listings.loc[0, "last_scraped"] = "19/09/2026"
def break_calendar_key(s): s.calendar.loc[1, "date"] = s.calendar.loc[0, "date"]
def break_available(s): s.calendar.loc[0, "available"] = "yes"
def break_calendar_date(s): s.calendar.loc[0, "date"] = "not a date"
def break_calendar_start(s): s.calendar.loc[0, "date"] = "2020-01-01"
def break_calendar_rows(s): s.calendar = s.calendar.iloc[:-30]
def break_review_id(s): s.reviews.loc[0, "id"] = None
def break_review_key(s): s.reviews.loc[1, ["id", "listing_id"]] = [100, 1]
def break_review_date(s): s.reviews.loc[0, "date"] = "yesterday"
def break_review_future(s): s.reviews.loc[0, "date"] = "2027-01-01"


ERROR_CASES = [
    ("listings.price_format", break_price_format),
    ("listings.price_positive", break_price_zero),
    ("listings.price_ceiling", break_price_ceiling),
    ("listings.price_missing_share", break_price_missing),
    ("listings.id_unique", break_duplicate_id),
    ("listings.host_id_present", break_host_id),
    ("listings.room_type_known", break_room_type),
    ("listings.neighbourhood_in_geojson", break_neighbourhood),
    ("listings.coordinates_in_boston", break_coordinates),
    ("listings.accommodates_range", break_accommodates),
    ("listings.last_scraped_is_date", break_last_scraped),
    ("calendar.key_unique", break_calendar_key),
    ("calendar.available_values", break_available),
    ("calendar.date_is_date", break_calendar_date),
    ("calendar.starts_at_snapshot", break_calendar_start),
    ("calendar.rows_per_listing", break_calendar_rows),
    ("reviews.id_present", break_review_id),
    ("reviews.id_listing_unique", break_review_key),
    ("reviews.date_is_date", break_review_date),
    ("reviews.not_after_last_scrape", break_review_future),
]


@pytest.mark.parametrize("rule,breaker", ERROR_CASES, ids=[c[0] for c in ERROR_CASES])
def test_breaking_an_error_rule_fails_the_build(rule, breaker):
    snap = make_snapshot()
    breaker(snap)
    results = run(snap)
    broken = result(results, rule)
    assert broken.severity == ERROR and not broken.ok and broken.bad >= 1
    with pytest.raises(ValidationError) as exc:
        validate.raise_on_failure(results)
    text = str(exc.value)
    assert rule in text and DATE in text  # names the rule and the snapshot


def warn_scraped_late(s): s.listings.loc[0, "last_scraped"] = "2026-10-20"
def warn_bedrooms_zero(s): s.listings["bedrooms"] = 0
def warn_empty_column(s): s.listings["bathrooms"] = None
def warn_max_nights(s): s.listings.loc[0, "maximum_nights"] = 2_147_483_647
def warn_min_nights(s): s.listings.loc[0, "minimum_nights"] = 400
def warn_price_low(s): s.listings.loc[0, "price"] = "$5.00"
def warn_price_high(s): s.listings.loc[0, "price"] = "$3,000.00"
def warn_calendar_orphan(s):
    ghost = s.calendar[s.calendar["listing_id"] == 1].assign(listing_id=999)  # a full year for a listing we do not have
    s.calendar = pd.concat([s.calendar, ghost], ignore_index=True)
def warn_review_orphan(s): s.reviews.loc[0, "listing_id"] = 999
def warn_review_reused(s): s.reviews.loc[1, ["id", "listing_id"]] = [100, 2]


WARN_CASES = [
    ("listings.scraped_within_a_day_of_snapshot", warn_scraped_late),
    ("listings.bedrooms_zero_share", warn_bedrooms_zero),
    ("listings.columns_entirely_empty", warn_empty_column),
    ("listings.maximum_nights_sentinel", warn_max_nights),
    ("listings.minimum_nights_extreme", warn_min_nights),
    ("listings.price_unusually_low", warn_price_low),
    ("listings.price_unusually_high", warn_price_high),
    ("calendar.listing_exists", warn_calendar_orphan),
    ("reviews.listing_exists", warn_review_orphan),
    ("reviews.id_not_reused_across_listings", warn_review_reused),
]


@pytest.mark.parametrize("rule,breaker", WARN_CASES, ids=[c[0] for c in WARN_CASES])
def test_known_problems_warn_but_only_fail_in_strict_mode(rule, breaker):
    snap = make_snapshot()
    breaker(snap)
    results = run(snap)
    flagged = result(results, rule)
    assert flagged.severity == WARN and flagged.status == "WARN"
    validate.raise_on_failure(results)  # does not raise
    with pytest.raises(ValidationError, match=rule):
        validate.raise_on_failure(results, strict=True)


def test_missing_column_is_reported_by_name_and_stops_other_rules():
    snap = make_snapshot()
    snap.listings = snap.listings.drop(columns=["price"])
    results = run(snap)
    assert [r.rule for r in results if not r.ok] == ["listings.required_columns"]
    with pytest.raises(ValidationError, match="price"):
        validate.raise_on_failure(results)


def test_error_message_has_count_total_and_example_keys():
    snap = make_snapshot()
    snap.listings.loc[0, "room_type"] = "Castle"
    msg = result(run(snap), "listings.room_type_known").message()
    assert "1 of 4" in msg and "Entire home/apt" in msg and "Examples: 1" in msg


def test_missing_price_share_boundary():
    snap = make_snapshot()
    snap.listings["price"] = ["$1.00"] * 4
    snap.listings.loc[0, "price"] = None  # 25% < 30% allowed
    assert result(run(snap), "listings.price_missing_share").ok


def write_raw(raw: Path, snap: validate.Snapshot) -> None:
    snap.listings.to_csv(raw / f"{snap.date}_listings.csv.gz", index=False)
    snap.calendar.to_csv(raw / f"{snap.date}_calendar.csv.gz", index=False)
    snap.reviews.to_csv(raw / f"{snap.date}_reviews.csv.gz", index=False)
    feats = [{"type": "Feature", "properties": {"neighbourhood": n}, "geometry": None}
             for n in sorted(snap.neighbourhoods)]
    (raw / f"{snap.date}_neighbourhoods.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}))


def test_main_exit_codes(tmp_path, capsys):
    for date in validate.SNAPSHOTS:
        write_raw(tmp_path, make_snapshot(date))
    assert validate.main(["--raw-dir", str(tmp_path), "--no-report"]) == 0

    bad = make_snapshot(validate.SNAPSHOTS[1])
    bad.listings.loc[0, "price"] = "100 USD"
    write_raw(tmp_path, bad)
    assert validate.main(["--raw-dir", str(tmp_path), "--no-report"]) == 1
    assert "listings.price_format" in capsys.readouterr().err


def test_main_tells_you_to_run_make_data_when_files_are_missing(tmp_path, capsys):
    assert validate.main(["--raw-dir", str(tmp_path), "--no-report"]) == 1
    assert "make data" in capsys.readouterr().err


@pytest.mark.skipif(not (RAW / f"{validate.SNAPSHOTS[0]}_listings.csv.gz").exists(),
                    reason="run `make data` first")
def test_frozen_snapshots_pass_all_error_rules():
    assert validate.main(["--no-report"]) == 0
