"""Validation checks for the Inside Airbnb Boston snapshots.

Run by `make audit`. Every rule is either

  error  a contract the rest of the pipeline relies on (unique keys, parseable
         prices, known room types, ...). One violation stops the build with exit
         code 1 and a message that names the rule, the snapshot, how many rows
         broke it and a few example keys.
  warn   a known problem in the scraped data. It is counted and written to the
         report, and it does not stop the build. `--strict` turns warnings into
         failures.

Usage:
    python3 src/validate.py                 # validate data/raw/, write report
    python3 src/validate.py --strict        # warnings fail too
    python3 src/validate.py --no-report     # do not write docs/validation_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from audit import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, SNAPSHOTS, parse_price

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORT_PATH = ROOT / "docs" / "validation_report.md"

ERROR, WARN = "error", "warn"

PRICE_PATTERN = r"^\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?$"  # "$1,250.00" or "$89"
ROOM_TYPES = {"Entire home/apt", "Private room", "Shared room", "Hotel room"}
PRICE_CEILING = 10_000          # above this a price is almost certainly an error
MAX_PRICE_MISSING_SHARE = 0.30  # observed: 15.7% (June), 20.2% (September)
MAX_ACCOMMODATES = 50
MAX_BEDROOMS_ZERO_SHARE = 0.05  # observed: 0.05% (June), 12.1% (September)
MAX_SCRAPE_LAG_DAYS = 1
MAX_NIGHTS_SENTINEL = 100_000   # the data holds 2,147,483,647
MIN_NIGHTS_EXTREME = 365
PRICE_LOW_WARN = 10
PRICE_HIGH_WARN = 2_500
ALLOWED_CALENDAR_ROWS = (365, 366)  # a year of dates, 366 when both ends are included

REQUIRED_COLUMNS = {
    "listings": [
        "id", "host_id", "price", "neighbourhood_cleansed", "room_type",
        "accommodates", "bedrooms", "latitude", "longitude", "minimum_nights",
        "maximum_nights", "last_scraped",
    ],
    "calendar": ["listing_id", "date", "available"],
    "reviews": ["id", "listing_id", "date"],
}
KEY_COLUMNS_THAT_MAY_BE_EMPTY = ["host_since", "bathrooms"]


class ValidationError(Exception):
    """Raised when at least one blocking rule is violated."""


@dataclass
class Result:
    snapshot: str
    rule: str
    severity: str
    bad: int
    total: int
    requirement: str
    ok: bool
    examples: list = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.ok:
            return "PASS"
        return "FAIL" if self.severity == ERROR else "WARN"

    def message(self) -> str:
        text = (
            f"[{self.status}] {self.snapshot} {self.rule}: "
            f"{self.bad:,} of {self.total:,} violate: {self.requirement}"
        )
        if self.examples and not self.ok:
            text += f" Examples: {', '.join(str(e) for e in self.examples[:5])}."
        return text


@dataclass
class Snapshot:
    date: str
    listings: pd.DataFrame
    calendar: pd.DataFrame
    reviews: pd.DataFrame
    neighbourhoods: set


def load_snapshot(date: str, raw_dir: Path = RAW_DIR) -> Snapshot:
    listings = pd.read_csv(raw_dir / f"{date}_listings.csv.gz", low_memory=False)
    calendar = pd.read_csv(
        raw_dir / f"{date}_calendar.csv.gz", usecols=["listing_id", "date", "available"]
    )
    reviews = pd.read_csv(
        raw_dir / f"{date}_reviews.csv.gz", usecols=["id", "listing_id", "date"]
    )
    with open(raw_dir / f"{date}_neighbourhoods.geojson", encoding="utf-8") as f:
        geo = json.load(f)
    hoods = {
        feat["properties"]["neighbourhood"]
        for feat in geo.get("features", [])
        if feat.get("properties", {}).get("neighbourhood")
    }
    return Snapshot(date, listings, calendar, reviews, hoods)


def _check(snap, rule, severity, bad, total, requirement, examples=None, ok=None):
    bad, total = int(bad), int(total)
    return Result(
        snapshot=snap.date,
        rule=rule,
        severity=severity,
        bad=bad,
        total=total,
        requirement=requirement,
        ok=(bad == 0) if ok is None else ok,
        examples=list(examples) if examples is not None else [],
    )


def _flag(snap, rule, severity, bad_mask, keys, requirement):
    """Rule of the form 'no row may be flagged by `bad_mask`'."""
    bad_mask = bad_mask.fillna(False)
    return _check(
        snap, rule, severity, bad_mask.sum(), len(bad_mask), requirement,
        examples=keys[bad_mask].head(5).tolist(),
    )


def check_schema(snap: Snapshot) -> list[Result]:
    results = []
    for table, cols in REQUIRED_COLUMNS.items():
        frame = getattr(snap, table)
        missing = [c for c in cols if c not in frame.columns]
        results.append(_check(
            snap, f"{table}.required_columns", ERROR, len(missing), len(cols),
            f"{table} must contain columns {cols}.", examples=missing,
        ))
    return results


def check_listings(snap: Snapshot) -> list[Result]:
    L, d = snap.listings, snap.date
    ids = L["id"]
    price_text = L["price"].astype("string")
    price = parse_price(L["price"])
    has_price = price_text.notna()
    r = []

    r.append(_check(snap, "listings.id_unique", ERROR,
                    ids.duplicated().sum() + ids.isna().sum(), len(L),
                    "listings.id must be non-null and unique.",
                    examples=ids[ids.duplicated(keep=False)].head(5).tolist()))
    r.append(_flag(snap, "listings.host_id_present", ERROR, L["host_id"].isna(), ids,
                   "every listing needs a host_id, because hosts get their own table."))
    r.append(_flag(snap, "listings.price_format", ERROR,
                   has_price & ~price_text.str.match(PRICE_PATTERN).fillna(False), ids,
                   'price text must look like "$1,234.56".'))
    r.append(_flag(snap, "listings.price_positive", ERROR, price <= 0, ids,
                   "a posted price must be greater than 0."))
    r.append(_flag(snap, "listings.price_ceiling", ERROR, price > PRICE_CEILING, ids,
                   f"a posted price must be at most ${PRICE_CEILING:,} per night."))
    missing = int(price_text.isna().sum())
    share = missing / max(len(L), 1)
    r.append(_check(snap, "listings.price_missing_share", ERROR, missing, len(L),
                    f"at most {MAX_PRICE_MISSING_SHARE:.0%} of listings may lack a price "
                    f"(observed {share:.1%}). Above that the posted-price population "
                    "is too narrow to describe Boston.",
                    ok=share <= MAX_PRICE_MISSING_SHARE))
    r.append(_flag(snap, "listings.room_type_known", ERROR,
                   ~L["room_type"].isin(ROOM_TYPES), ids,
                   f"room_type must be one of {sorted(ROOM_TYPES)}."))
    r.append(_flag(snap, "listings.neighbourhood_in_geojson", ERROR,
                   ~L["neighbourhood_cleansed"].isin(snap.neighbourhoods), ids,
                   "neighbourhood_cleansed must be a neighbourhood in neighbourhoods.geojson."))
    in_box = L["latitude"].between(LAT_MIN, LAT_MAX) & L["longitude"].between(LON_MIN, LON_MAX)
    r.append(_flag(snap, "listings.coordinates_in_boston", ERROR, ~in_box, ids,
                   f"latitude in [{LAT_MIN}, {LAT_MAX}] and longitude in [{LON_MIN}, {LON_MAX}]."))
    r.append(_flag(snap, "listings.accommodates_range", ERROR,
                   ~L["accommodates"].between(1, MAX_ACCOMMODATES), ids,
                   f"accommodates must be between 1 and {MAX_ACCOMMODATES}."))
    scraped = pd.to_datetime(L["last_scraped"], format="%Y-%m-%d", errors="coerce")
    r.append(_flag(snap, "listings.last_scraped_is_date", ERROR, scraped.isna(), ids,
                   "last_scraped must be a YYYY-MM-DD date."))

    # Known problems in the scrape: counted, reported, not blocking.
    late = (scraped - pd.Timestamp(d)).dt.days > MAX_SCRAPE_LAG_DAYS
    r.append(_flag(snap, "listings.scraped_within_a_day_of_snapshot", WARN, late, ids,
                   f"last_scraped should be at most {MAX_SCRAPE_LAG_DAYS} day after the snapshot date {d}. "
                   "Later dates mean the snapshot mixes scrape days, so it is not one point in time."))
    studios = L["bedrooms"] == 0
    zero_share = studios.mean()
    r.append(_check(snap, "listings.bedrooms_zero_share", WARN, studios.sum(), len(L),
                    f"at most {MAX_BEDROOMS_ZERO_SHARE:.0%} of listings should report 0 bedrooms "
                    f"(observed {zero_share:.1%}). A jump suggests missing values were "
                    "recoded as 0; studios and missing values cannot be told apart.",
                    examples=ids[studios].head(5).tolist(), ok=zero_share <= MAX_BEDROOMS_ZERO_SHARE))
    empty = [c for c in KEY_COLUMNS_THAT_MAY_BE_EMPTY if c in L and L[c].isna().all()]
    r.append(_check(snap, "listings.columns_entirely_empty", WARN, len(empty),
                    len(KEY_COLUMNS_THAT_MAY_BE_EMPTY),
                    f"{KEY_COLUMNS_THAT_MAY_BE_EMPTY} should hold values; use "
                    "bathrooms_text instead of an empty bathrooms.", examples=empty))
    r.append(_flag(snap, "listings.maximum_nights_sentinel", WARN,
                   L["maximum_nights"] >= MAX_NIGHTS_SENTINEL, ids,
                   f"maximum_nights >= {MAX_NIGHTS_SENTINEL:,} is a placeholder (2,147,483,647), not a real limit."))
    r.append(_flag(snap, "listings.minimum_nights_extreme", WARN,
                   L["minimum_nights"] > MIN_NIGHTS_EXTREME, ids,
                   f"minimum_nights above {MIN_NIGHTS_EXTREME} is not a short-term rental."))
    r.append(_flag(snap, "listings.price_unusually_low", WARN, price < PRICE_LOW_WARN, ids,
                   f"a nightly price under ${PRICE_LOW_WARN} is probably an error."))
    r.append(_flag(snap, "listings.price_unusually_high", WARN, price > PRICE_HIGH_WARN, ids,
                   f"a nightly price above ${PRICE_HIGH_WARN:,} needs a sensitivity check."))
    return r


def check_calendar(snap: Snapshot) -> list[Result]:
    C, d = snap.calendar, snap.date
    r = []
    dates = pd.to_datetime(C["date"], format="%Y-%m-%d", errors="coerce")
    dup = C.duplicated(subset=["listing_id", "date"])
    r.append(_flag(snap, "calendar.key_unique", ERROR, dup, C["listing_id"],
                   "(listing_id, date) must be unique."))
    r.append(_flag(snap, "calendar.available_values", ERROR,
                   ~C["available"].isin(["t", "f"]), C["listing_id"],
                   "available must be 't' or 'f'."))
    r.append(_flag(snap, "calendar.date_is_date", ERROR, dates.isna(), C["listing_id"],
                   "date must be a YYYY-MM-DD date."))
    r.append(_flag(snap, "calendar.starts_at_snapshot", ERROR,
                   dates < pd.Timestamp(d), C["listing_id"],
                   f"no calendar date may be before the snapshot date {d}."))
    per_listing = C.groupby("listing_id").size()
    bad = ~per_listing.isin(ALLOWED_CALENDAR_ROWS)
    r.append(_check(snap, "calendar.rows_per_listing", ERROR, bad.sum(), len(per_listing),
                    f"each listing needs {' or '.join(map(str, ALLOWED_CALENDAR_ROWS))} calendar rows, one per date.",
                    examples=per_listing[bad].head(5).index.tolist()))
    orphan = ~C["listing_id"].isin(snap.listings["id"])
    r.append(_flag(snap, "calendar.listing_exists", WARN, orphan, C["listing_id"],
                   "every calendar row should belong to a listing in listings.csv.gz "
                   "(orphan rows are dropped by an inner join)."))
    return r


def check_reviews(snap: Snapshot) -> list[Result]:
    R, d = snap.reviews, snap.date
    r = []
    dates = pd.to_datetime(R["date"], format="%Y-%m-%d", errors="coerce")
    r.append(_flag(snap, "reviews.id_present", ERROR, R["id"].isna(), R["listing_id"],
                   "every review needs an id."))
    r.append(_flag(snap, "reviews.id_listing_unique", ERROR,
                   R.duplicated(subset=["id", "listing_id"]), R["id"],
                   "(id, listing_id) must be unique: a review may not be repeated for the same listing."))
    r.append(_flag(snap, "reviews.date_is_date", ERROR, dates.isna(), R["id"],
                   "date must be a YYYY-MM-DD date."))
    last_scrape = pd.to_datetime(snap.listings["last_scraped"], format="%Y-%m-%d", errors="coerce").max()
    r.append(_flag(snap, "reviews.not_after_last_scrape", ERROR,
                   dates > last_scrape, R["id"],
                   f"no review may be dated after the latest last_scraped in listings ({last_scrape.date()}); "
                   "a later date would mean the review file and the listings file come from different scrapes."))
    r.append(_flag(snap, "reviews.id_not_reused_across_listings", WARN,
                   R["id"].duplicated(keep="first") & ~R.duplicated(subset=["id", "listing_id"]),
                   R["id"], "review id alone is not a key if the same id appears under several "
                   "listings; use (id, listing_id), and count a review once per id for text."))
    orphan = ~R["listing_id"].isin(snap.listings["id"])
    r.append(_flag(snap, "reviews.listing_exists", WARN, orphan, R["listing_id"],
                   "every review should belong to a listing in listings.csv.gz."))
    return r


def validate_snapshot(snap: Snapshot) -> list[Result]:
    results = check_schema(snap)
    if any(not x.ok for x in results):
        return results  # the other rules need these columns
    return results + check_listings(snap) + check_calendar(snap) + check_reviews(snap)


def failures(results: list[Result], strict: bool = False) -> list[Result]:
    return [x for x in results if not x.ok and (x.severity == ERROR or strict)]


def raise_on_failure(results: list[Result], strict: bool = False) -> None:
    bad = failures(results, strict)
    if bad:
        lines = [f"Validation failed: {len(bad)} rule(s) violated."] + [x.message() for x in bad]
        raise ValidationError("\n".join(lines))


def write_report(results: list[Result], path: Path = REPORT_PATH) -> None:
    lines = [
        "# Validation report",
        "",
        "Generated by `src/validate.py` (run by `make audit`). Do not edit by hand.",
        "",
        "- **error** rules are contracts the pipeline relies on. A violation fails `make audit`.",
        "- **warn** rules are known problems in the scraped data. They are counted here and do not fail the build (`--strict` makes them fail).",
        "",
    ]
    for snap in dict.fromkeys(x.snapshot for x in results):
        rows = [x for x in results if x.snapshot == snap]
        lines += [f"## Snapshot {snap}", "",
                  "| Rule | Severity | Status | Rows violating | Rows checked | Requirement |",
                  "| :--- | :--- | :--- | ---: | ---: | :--- |"]
        for x in rows:
            lines.append(f"| `{x.rule}` | {x.severity} | {x.status} | {x.bad:,} | {x.total:,} | {x.requirement} |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate the Boston snapshots in data/raw/.")
    ap.add_argument("--strict", action="store_true", help="treat warnings as failures")
    ap.add_argument("--no-report", action="store_true", help="do not write the markdown report")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = ap.parse_args(argv)

    results: list[Result] = []
    for date in SNAPSHOTS:
        try:
            snap = load_snapshot(date, args.raw_dir)
        except (OSError, ValueError, KeyError) as exc:
            print(f"Validation failed: cannot read snapshot {date}: {exc}\n"
                  "Run `make data` first.", file=sys.stderr)
            return 1
        results += validate_snapshot(snap)

    for x in results:
        print(x.message() if not x.ok else f"[PASS] {x.snapshot} {x.rule}")
    if not args.no_report:
        write_report(results)
        print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")
    try:
        raise_on_failure(results, args.strict)
    except ValidationError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    n_warn = sum(1 for x in results if not x.ok and x.severity == WARN)
    print(f"\nAll {sum(x.severity == ERROR for x in results)} error rules passed; {n_warn} known-issue warning(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
