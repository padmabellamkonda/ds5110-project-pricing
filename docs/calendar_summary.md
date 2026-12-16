# Calendar summary (DuckDB)

One row per listing: days in the calendar, days available, and the number of times availability
changes from one day to the next (`LAG` over each listing's dates). Written by `src/calendar_summary.py`
to `data/derived/calendar_summary.parquet` (8,782 rows).

| Snapshot | Calendar rows | Listings summarized | Listings with no row in listings.csv |
|---|---|---|---|
| 2026-06-15 | 1,611,110 | 4,414 | 36 |
| 2026-09-19 | 1,594,327 | 4,368 | 0 |

An unavailable day is not always a booking: hosts also block dates themselves.
