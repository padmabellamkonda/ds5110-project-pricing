PRAGMA foreign_keys = ON;

-- One row per host per snapshot. A host owns many listings, so these facts are stored once.
-- Host names, photos and text are left out on purpose: the analysis does not need them.
CREATE TABLE IF NOT EXISTS hosts (
    snapshot TEXT NOT NULL,
    host_id INTEGER NOT NULL,
    host_is_superhost TEXT CHECK (host_is_superhost IN ('t', 'f')),
    host_identity_verified TEXT CHECK (host_identity_verified IN ('t', 'f')),
    host_listings_count INTEGER CHECK (host_listings_count >= 0),
    PRIMARY KEY (snapshot, host_id)
);

CREATE TABLE IF NOT EXISTS listings (
    snapshot TEXT NOT NULL,
    id INTEGER NOT NULL,
    name TEXT,
    description TEXT,
    host_id INTEGER NOT NULL,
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
    PRIMARY KEY (snapshot, id),
    FOREIGN KEY (snapshot, host_id) REFERENCES hosts(snapshot, host_id)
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
