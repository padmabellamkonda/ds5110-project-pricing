import sqlite3
from pathlib import Path
import pandas as pd
import pytest
from src.audit import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, SNAPSHOTS, parse_bathrooms_text, parse_price

DB_PATH = Path("data/processed/airbnb_boston.sqlite")
AUDIT_MD = Path("docs/data_audit.md")


def test_parse_price():
    s = pd.Series(["$150.00", "$1,250.50", None, "invalid"])
    out = parse_price(s)
    assert out.iloc[0] == 150.0
    assert out.iloc[1] == 1250.5
    assert pd.isna(out.iloc[2])
    assert pd.isna(out.iloc[3])


def test_parse_bathrooms_text():
    s = pd.Series(["1.5 baths", "Shared half-bath", "2 shared baths", None])
    out = parse_bathrooms_text(s)
    assert list(out[:3]) == [1.5, 0.5, 2.0]
    assert pd.isna(out.iloc[3])


def test_audit_report_exists():
    assert AUDIT_MD.exists(), "docs/data_audit.md must be generated"
    text = AUDIT_MD.read_text(encoding="utf-8")
    assert "2026-06-15" in text and "2026-09-19" in text


@pytest.mark.skipif(not DB_PATH.exists(), reason="Run src/load_sqlite.py first")
def test_sqlite_schema_and_integrity():
    with sqlite3.connect(DB_PATH) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"listings", "calendar", "reviews"}.issubset(tables)

        for snap in SNAPSHOTS:
            total, distinct_ids = conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT id) FROM listings WHERE snapshot = ?",
                (snap,),
            ).fetchone()
            assert total > 0
            assert total == distinct_ids

            bad_coords = conn.execute(
                """
                SELECT COUNT(*) FROM listings
                WHERE snapshot = ?
                  AND (latitude NOT BETWEEN ? AND ? OR longitude NOT BETWEEN ? AND ?)
                """,
                (snap, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX),
            ).fetchone()[0]
            assert bad_coords == 0

            orphans = conn.execute(
                """
                SELECT COUNT(*) FROM calendar c
                LEFT JOIN listings l ON c.snapshot = l.snapshot AND c.listing_id = l.id
                WHERE c.snapshot = ? AND l.id IS NULL
                """,
                (snap,),
            ).fetchone()[0]
            assert orphans == 0
