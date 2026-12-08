import numpy as np
import pandas as pd
from src.train import CAT_FEATURES, NUM_FEATURES, build_pipeline


def test_pipeline_handles_missing_values_without_leakage():
    rng = np.random.default_rng(42)
    n = 30
    X = pd.DataFrame(
        {
            "accommodates": rng.integers(1, 6, size=n),
            "bedrooms": [np.nan if i % 3 == 0 else float(i % 4) for i in range(n)],
            "bathrooms_parsed": [np.nan if i % 4 == 0 else 1.5 for i in range(n)],
            "minimum_nights": rng.integers(1, 5, size=n),
            "availability_365": rng.integers(0, 365, size=n),
            "number_of_reviews": rng.integers(0, 100, size=n),
            "review_scores_rating": [np.nan if i % 5 == 0 else 4.8 for i in range(n)],
            "neighbourhood_cleansed": ["Back Bay" if i % 2 == 0 else "Dorchester" for i in range(n)],
            "room_type": ["Entire home/apt" if i % 2 == 0 else "Private room" for i in range(n)],
            "property_type": ["Entire rental unit"] * n,
        }
    )
    y = rng.normal(5.2, 0.5, size=n)

    pipe = build_pipeline(alpha=1.0)
    pipe.fit(X[:20], y[:20])
    preds = pipe.predict(X[20:])
    assert preds.shape == (10,)
    assert not np.isnan(preds).any()
    assert set(NUM_FEATURES + CAT_FEATURES).issubset(X.columns)
