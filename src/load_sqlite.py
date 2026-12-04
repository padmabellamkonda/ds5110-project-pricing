import sqlite3
from pathlib import Path
import pandas as pd
from audit import RAW_DIR, SNAPSHOTS, parse_bathrooms_text, parse_price

SCHEMA_PATH = Path("sql/schema.sql")
DB_PATH = Path("data/processed/airbnb_boston.sqlite")


def load_all() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

        for snap in SNAPSHOTS:
            # 1. Listings
            listings = pd.read_csv(RAW_DIR / f"{snap}_listings.csv.gz", low_memory=False)
            listings = listings.drop_duplicates(subset=["id"]).copy()
            listings["snapshot"] = snap
            listings["price"] = parse_price(listings["price"])
            listings["bathrooms_parsed"] = parse_bathrooms_text(listings["bathrooms_text"])

            listing_cols = [
                "snapshot", "id", "name", "host_id", "neighbourhood_cleansed",
                "latitude", "longitude", "property_type", "room_type", "accommodates",
                "bedrooms", "bathrooms", "bathrooms_text", "bathrooms_parsed", "price",
                "minimum_nights", "maximum_nights", "availability_365",
                "number_of_reviews", "review_scores_rating",
            ]
            listings[listing_cols].to_sql("listings", conn, if_exists="append", index=False)
            valid_ids = set(listings["id"])

            # 2. Calendar
            cal = pd.read_csv(
                RAW_DIR / f"{snap}_calendar.csv.gz",
                usecols=["listing_id", "date", "available"],
                low_memory=False,
            )
            cal = cal[cal["listing_id"].isin(valid_ids)].drop_duplicates(subset=["listing_id", "date"]).copy()
            cal["snapshot"] = snap
            cal[["snapshot", "listing_id", "date", "available"]].to_sql(
                "calendar", conn, if_exists="append", index=False
            )

            # 3. Reviews
            rev = pd.read_csv(
                RAW_DIR / f"{snap}_reviews.csv.gz",
                usecols=["id", "listing_id", "date", "reviewer_id"],
                low_memory=False,
            )
            rev = rev[rev["listing_id"].isin(valid_ids)].drop_duplicates(subset=["id"]).copy()
            rev["snapshot"] = snap
            rev[["snapshot", "id", "listing_id", "date", "reviewer_id"]].to_sql(
                "reviews", conn, if_exists="append", index=False
            )

    print(f"Loaded SQLite database at {DB_PATH}")


if __name__ == "__main__":
    load_all()
