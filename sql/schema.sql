PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS listings (
    snapshot TEXT NOT NULL,
    id INTEGER NOT NULL,
    name TEXT,
    host_id INTEGER,
    neighbourhood_cleansed TEXT,
    latitude REAL,
    longitude REAL,
    property_type TEXT,
    room_type TEXT,
    accommodates INTEGER,
    bedrooms REAL,
    bathrooms REAL,
    bathrooms_text TEXT,
    bathrooms_parsed REAL,
    price REAL,
    minimum_nights INTEGER,
    maximum_nights INTEGER,
    availability_365 INTEGER,
    number_of_reviews INTEGER,
    review_scores_rating REAL,
    PRIMARY KEY (snapshot, id)
);

CREATE TABLE IF NOT EXISTS calendar (
    snapshot TEXT NOT NULL,
    listing_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    available TEXT,
    PRIMARY KEY (snapshot, listing_id, date),
    FOREIGN KEY (snapshot, listing_id) REFERENCES listings(snapshot, id)
);

CREATE TABLE IF NOT EXISTS reviews (
    snapshot TEXT NOT NULL,
    id INTEGER NOT NULL,
    listing_id INTEGER NOT NULL,
    date TEXT,
    reviewer_id INTEGER,
    PRIMARY KEY (snapshot, id),
    FOREIGN KEY (snapshot, listing_id) REFERENCES listings(snapshot, id)
);
