from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor

from model_training import CATEGORICAL, NUMERIC, load_folds, load_split, make_model
from zurich_airbnb.data import load_data, unmatched_neighbourhoods
from zurich_airbnb.split import assign_holdout


def test_prepared_listings() -> None:
    """Check listing IDs, usable prices and the neighbourhood join."""
    raw = load_data()
    prepared = pd.read_parquet("data/listings_clean.parquet")
    # The prepared rows must come from the supplied snapshot
    assert len(raw) == 3174 and len(prepared) == 2091
    assert prepared["id"].is_unique and set(prepared["id"]) <= set(raw["id"])
    assert prepared["price_chf"].gt(0).all()
    assert unmatched_neighbourhoods(raw) == []


def test_saved_splits() -> None:
    """Check that the saved split is reproducible and keeps each host together."""
    development = load_folds(Path("data"))
    holdout = load_split(Path("data"), "test")
    # Rebuild the assignment from the configured seed
    prepared = pd.read_parquet("data/listings_clean.parquet")
    saved = pd.read_parquet("data/split_v1.parquet")
    pd.testing.assert_frame_equal(saved, assign_holdout(prepared))
    assert len(development) + len(holdout) == len(prepared)
    assert abs(len(holdout) / len(prepared) - 0.20) <= 0.01
    assert set(development["host_id"]).isdisjoint(holdout["host_id"])
    assert development.groupby("host_id")["fold"].nunique().eq(1).all()


def test_pipeline_output() -> None:
    """Check that the pipeline predicts for an unseen property type."""
    data = pd.DataFrame({
        "accommodates": [1, 2], "bedrooms": [1, 1], "beds": [None, 2],
        "room_type": ["Private room", "Entire home/apt"], "property_type": ["Room", "Flat"],
    })
    pipeline = make_model(DummyRegressor(strategy="median"), NUMERIC, CATEGORICAL)
    pipeline.fit(data, [100, 200])
    # A category seen only in validation should still yield a prediction
    result = pipeline.predict(data.iloc[:1].assign(property_type="Chalet"))
    assert result.tolist() == [150]
