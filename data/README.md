# Data card

## Source
- **Publisher:** Inside Airbnb (Murray Cox)
- **URL:** https://insideairbnb.com/get-the-data/ (Boston, Massachusetts, United States section)
- **Collection Method:** Automated public web scrape of Airbnb listing pages in Boston, MA. Because this is a point-in-time scrape rather than a random sample, hidden, unlisted, or removed properties are excluded.

## Snapshots
- **Build Snapshot (Training/Development):** June 15, 2026
- **Test Snapshot (Later Validation):** September 19, 2026

## License
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Attribution Requirements:** Requires giving clear credit to Inside Airbnb (in `README.md` and on the final GitHub Pages site), providing a link to the CC BY 4.0 license, and noting if any modifications were made to the data.

## Files
- `2026-06-15_listings.csv.gz` & `2026-09-19_listings.csv.gz`: One row per listing (4,378 rows in June, 4,368 in September; 90 columns in both); primary source for nightly `price` (stored as text), `neighbourhood_cleansed`, `room_type`, `bedrooms`, and host metadata.
- `2026-06-15_calendar.csv.gz` & `2026-09-19_calendar.csv.gz`: One row per listing per date (1,611,110 rows in June, 1,594,327 in September); columns `listing_id`, `date`, `available` (`t` or `f`), `minimum_nights` and `maximum_nights`. It has no price column; it is used to inspect 365-day forward availability.
- `2026-06-15_reviews.csv.gz` & `2026-09-19_reviews.csv.gz`: One row per guest review (252,910 rows in June, 267,731 in September); used for text-based feature extraction/checks alongside listing descriptions.
- `2026-06-15_neighbourhoods.geojson` & `2026-09-19_neighbourhoods.geojson`: One polygon per Boston neighborhood (26 features in both snapshots); used for spatial grouping and optional neighborhood price mapping.

## Known limits
- **Advertised Base Price vs. Realized Price:** The `price` column in `listings.csv.gz` records the host's listed base rate on the day of the scrape, not the final transaction price paid by guests (which varies dynamically and omits cleaning and service fees).
- **Spatial & Property-Type Confounding:** Entire homes are heavily concentrated in downtown Boston neighborhoods, making neighborhood location and room type strongly confounded when modeling price drivers.

## Derived files
- `data/processed/airbnb_boston.sqlite` (`make sqlite`): `hosts`, `listings`, `calendar` and `reviews`, with keys and constraints from `sql/schema.sql`. The `hosts` table keeps only `host_is_superhost`, `host_identity_verified` and `host_listings_count`. Host names, photos and profile text are not copied.
- `data/derived/*_calendar.parquet` (`make parquet`): the calendar files with stated column types.
- `data/derived/calendar_summary.parquet` (`make calendar`): one row per listing and snapshot, from DuckDB. See `docs/calendar_summary.md`.
- All of these are rebuilt by `make all` and are not committed.

## Known gaps in the files
- **Missing price:** 685 of 4,378 listings (15.65%) in June and 882 of 4,368 (20.19%) in September. In June, every listing with `availability_365` equal to 0 has no price.
- **Bathrooms and bedrooms:** `bathrooms` is empty for 23.53% of June listings and for all September listings; `bathrooms_text` is used instead (`bathrooms_parsed`). `bedrooms` is empty for 28.80% of June listings and none in September.
- **Host start date:** `host_since` is empty in every row of both snapshots.
- **Rows with no parent listing:** 36 listings in the June calendar (13,140 rows) and 493 June reviews have no row in the June listings file.
- **Duplicate review ids:** 886 in September, none in June. The loader keeps the first row of each id.

## Checksums
- **Location:** `MANIFEST.sha256` in the repository root.
- **Verification:** Run `make data` from the repository root (which runs `sha256sum -c MANIFEST.sha256` on Linux/Windows or `shasum -a 256 -c MANIFEST.sha256` on macOS) to verify the SHA-256 hashes of all files in `data/raw/`.
