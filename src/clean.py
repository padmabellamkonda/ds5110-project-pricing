"""Rows 3 and 4: vectorized cleaning and joins with checked row counts.

Every step works on whole columns. There are no loops over the rows of the listings table.
"""
import pandas as pd

try:
    from src.audit import parse_bathrooms_text, parse_price
except ImportError:
    from audit import parse_bathrooms_text, parse_price

HOST_COLS = ["host_id", "host_is_superhost", "host_identity_verified", "host_listings_count"]


def clean_listings(raw: pd.DataFrame, snap: str) -> pd.DataFrame:
    """One row per listing, with price as a number and bathrooms read from bathrooms_text."""
    listings = raw[~raw.duplicated(subset="id")].copy()
    listings["snapshot"] = snap
    listings["price"] = parse_price(listings["price"])
    listings["bathrooms_parsed"] = parse_bathrooms_text(listings["bathrooms_text"])
    return listings


def split_hosts(listings: pd.DataFrame) -> pd.DataFrame:
    """One row per host. Host facts must be the same on every listing of that host."""
    hosts = listings[["snapshot"] + HOST_COLS]
    hosts = hosts[~hosts.duplicated()]
    assert not hosts["host_id"].duplicated().any(), "a host has different facts on different listings"
    return hosts


def checked_merge(left, right, on, expected, how="left"):
    """Join two tables and check the row counts.

    expected is the cardinality we state before the join:
    "one_to_one", "many_to_one" or "one_to_many". pandas raises an error if it is wrong.
    A left join must also keep every row of the left table, and must not add rows
    when the right side has at most one match for each left row.
    """
    merged = pd.merge(left, right, on=on, how=how, validate=expected)
    if how == "left" and expected in ("one_to_one", "many_to_one"):
        assert len(merged) == len(left), f"{expected} join changed the row count: {len(left)} to {len(merged)}"
    print(f"join on {on}: {len(left)} rows and {len(right)} rows give {len(merged)} rows ({expected})")
    return merged
