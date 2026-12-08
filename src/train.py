import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.audit import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN
except ImportError:
    from audit import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN

DB_PATH = Path("data/processed/airbnb_boston.sqlite")
METRICS_PATH = Path("metrics/baseline.json")

NUM_FEATURES = [
    "accommodates",
    "bedrooms",
    "bathrooms_parsed",
    "minimum_nights",
    "availability_365",
    "number_of_reviews",
    "review_scores_rating",
]
CAT_FEATURES = ["neighbourhood_cleansed", "room_type", "property_type"]


def load_clean_listings() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT *
            FROM listings
            WHERE price IS NOT NULL
              AND price > 0
              AND latitude BETWEEN ? AND ?
              AND longitude BETWEEN ? AND ?
            """,
            conn,
            params=(LAT_MIN, LAT_MAX, LON_MIN, LON_MAX),
        )
    df["log_price"] = np.log(df["price"])
    return df


def build_pipeline(alpha: float = 10.0) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUM_FEATURES),
            ("cat", categorical_transformer, CAT_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def evaluate_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    y_true_usd = np.exp(y_true_log)
    y_pred_usd = np.exp(y_pred_log)
    return {
        "rmse_log": round(float(root_mean_squared_error(y_true_log, y_pred_log)), 4),
        "mae_log": round(float(mean_absolute_error(y_true_log, y_pred_log)), 4),
        "rmse_usd": round(float(root_mean_squared_error(y_true_usd, y_pred_usd)), 2),
        "mae_usd": round(float(mean_absolute_error(y_true_usd, y_pred_usd)), 2),
    }


def run_training() -> dict:
    df = load_clean_listings()
    june = df[df["snapshot"] == "2026-06-15"].copy()
    sept = df[df["snapshot"] == "2026-09-19"].copy()

    features = NUM_FEATURES + CAT_FEATURES
    X_train, X_val, y_train, y_val = train_test_split(
        june[features],
        june["log_price"].to_numpy(),
        test_size=0.2,
        random_state=42,
        stratify=june["room_type"],
    )

    # 1. Dummy median benchmark
    dummy = DummyRegressor(strategy="median")
    dummy.fit(X_train, y_train)
    dummy_val = evaluate_predictions(y_val, dummy.predict(X_val))

    # 2. Ridge baseline with in-pipeline imputation
    pipe = build_pipeline(alpha=10.0)
    pipe.fit(X_train, y_train)
    ridge_val = evaluate_predictions(y_val, pipe.predict(X_val))

    # 3. Cross-snapshot generalization (trained on June, tested on September)
    ridge_sept = evaluate_predictions(sept["log_price"].to_numpy(), pipe.predict(sept[features]))

    # Extract top positive & negative drivers from Ridge coefficients
    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_
    coef_pairs = sorted(zip(feature_names, coefs), key=lambda x: x[1])
    top_negative = [{"feature": f, "coef": round(float(c), 4)} for f, c in coef_pairs[:5]]
    top_positive = [{"feature": f, "coef": round(float(c), 4)} for f, c in coef_pairs[-5:][::-1]]

    results = {
        "n_june_priced": int(len(june)),
        "n_sept_priced": int(len(sept)),
        "june_val_dummy": dummy_val,
        "june_val_ridge": ridge_val,
        "sept_temporal_ridge": ridge_sept,
        "top_positive_drivers": top_positive,
        "top_negative_drivers": top_negative,
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_training()
