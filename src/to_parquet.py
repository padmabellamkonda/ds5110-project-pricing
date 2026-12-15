"""Row 7: convert each calendar file to Parquet once, with the column types stated.

The calendar has about 1.6 million rows per snapshot. Parquet keeps the types and is
read by column, so later steps read only what they need. Dates stay as text: they are
ISO dates (2026-06-16), so they sort in date order.
Run: python src/to_parquet.py    Writes data/derived/<snapshot>_calendar.parquet
"""
from pathlib import Path

import pandas as pd

from audit import RAW_DIR, SNAPSHOTS

OUT = Path("data/derived")
OUT.mkdir(parents=True, exist_ok=True)

dtypes = {
    "listing_id": "int64",
    "date": "string",
    "available": "string",
    "minimum_nights": "float64",
    "maximum_nights": "float64",
}

for snap in SNAPSHOTS:
    calendar = pd.read_csv(RAW_DIR / f"{snap}_calendar.csv.gz", dtype=dtypes)
    calendar.to_parquet(OUT / f"{snap}_calendar.parquet", index=False, row_group_size=500_000)
    back = pd.read_parquet(OUT / f"{snap}_calendar.parquet", columns=["listing_id"])
    assert len(back) == len(calendar), "Parquet file has a different row count than the CSV"
    print(snap, len(calendar), "calendar rows written to Parquet")
