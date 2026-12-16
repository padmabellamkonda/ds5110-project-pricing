"""Row 7: DuckDB summary of the calendar, one row per listing.

LAG() looks at the previous day of the same listing, so we can count how many times
availability changes. A change from available to unavailable is not always a booking:
hosts also block dates themselves.
Run: python src/calendar_summary.py
Writes data/derived/calendar_summary.parquet and docs/calendar_summary.md
"""
from pathlib import Path

import duckdb
import pandas as pd

from audit import RAW_DIR, SNAPSHOTS
from clean import checked_merge, clean_listings

OUT = Path("data/derived/calendar_summary.parquet")
REPORT = Path("docs/calendar_summary.md")

summaries = []
lines = []
for snap in SNAPSHOTS:
    per_listing = duckdb.sql(f"""
        WITH days AS (
            SELECT listing_id, available,
                   LAG(available) OVER (PARTITION BY listing_id ORDER BY date) AS prev_available
            FROM 'data/derived/{snap}_calendar.parquet'
        ),
        totals AS (
            SELECT listing_id, COUNT(*) AS n_days FROM days GROUP BY listing_id
        ),
        open_days AS (
            SELECT listing_id, COUNT(*) AS days_available FROM days
            WHERE available = 't' GROUP BY listing_id
        ),
        changes AS (
            SELECT listing_id, COUNT(*) AS n_changes FROM days
            WHERE available <> prev_available GROUP BY listing_id
        )
        SELECT listing_id, n_days, days_available, n_changes
        FROM totals
        LEFT JOIN open_days USING (listing_id)
        LEFT JOIN changes USING (listing_id)
    """).df()
    # A listing with no open days or no changes has no row in those two tables, so the left join gives NULL. That means 0.
    COUNTS = ["days_available", "n_changes"]
    per_listing[COUNTS] = per_listing[COUNTS].fillna(0).astype(int)

    n_rows = int(duckdb.sql(f"SELECT COUNT(*) AS n FROM 'data/derived/{snap}_calendar.parquet'").df()["n"][0])

    # Join to the listings table. We expect one summary row for each listing, so the join is one to one.
    raw = pd.read_csv(RAW_DIR / f"{snap}_listings.csv.gz", low_memory=False)
    listings = clean_listings(raw, snap)
    keep = listings.assign(listing_id=listings["id"])[["listing_id", "room_type", "neighbourhood_cleansed"]]
    per_listing = checked_merge(per_listing, keep, on="listing_id", expected="one_to_one")
    no_listing = int(per_listing["room_type"].isna().sum())

    per_listing["snapshot"] = snap
    summaries.append(per_listing)
    lines.append(f"| {snap} | {n_rows:,} | {len(per_listing):,} | {no_listing} |")

summary = pd.concat(summaries, ignore_index=True)
summary.to_parquet(OUT, index=False)

REPORT.write_text(
    "# Calendar summary (DuckDB)\n\n"
    "One row per listing: days in the calendar, days available, and the number of times availability\n"
    "changes from one day to the next (`LAG` over each listing's dates). Written by `src/calendar_summary.py`\n"
    f"to `data/derived/calendar_summary.parquet` ({len(summary):,} rows).\n\n"
    "| Snapshot | Calendar rows | Listings summarized | Listings with no row in listings.csv |\n"
    "|---|---|---|---|\n" + "\n".join(lines) + "\n\n"
    "An unavailable day is not always a booking: hosts also block dates themselves.\n",
    encoding="utf-8",
)
print(len(summary), "rows written to", OUT)
