import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from zurich_airbnb.feature_engineering import (
    AMENITY_COLUMNS, AmenityTransformer, bathroom_features, facility_features,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('["Wi-Fi","Kitchen","kitchen"]', [2, 1, 1]),
        ('["Fast wifi - 80 Mbps","Kitchenette"]', [2, 1, 0]),
        ('["Pocket wifi"]', [1, 1, 0]),
        ("[]", [0, 0, 0]),
        (None, [np.nan, np.nan, np.nan]),
        ("broken JSON", [np.nan, np.nan, np.nan]),
        ('{"label":"Wifi"}', [np.nan, np.nan, np.nan]),
        ("[7]", [np.nan, np.nan, np.nan]),
    ],
)
def test_amenity_transformer(raw: str | None, expected: list[float]) -> None:
    """Check the feature values, names and listing index."""
    data = pd.DataFrame({"amenities": [raw]}, index=[42])
    transformer = clone(AmenityTransformer())
    actual = transformer.fit_transform(data)
    # A missing amenity record produces NaNs while an empty list gives zeros
    np.testing.assert_allclose(actual.iloc[0], expected, equal_nan=True)
    assert actual.index.tolist() == [42]
    assert actual.columns.tolist() == transformer.get_feature_names_out().tolist() == AMENITY_COLUMNS


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.5 shared baths", [1.5, 1, 0]),
        ("Private half-bath", [0.5, 0, 1]),
        ("0 baths", [0, 0, 0]),
        ("2 baths", [2, 0, 0]),
        ("Bath details unavailable", [np.nan, np.nan, np.nan]),
        (None, [np.nan, np.nan, np.nan]),
    ],
)
def test_bathroom_features(raw: str | None, expected: list[float]) -> None:
    """Check bathroom counts, access and missing labels."""
    listings = pd.DataFrame({"bathrooms_text": pd.Series([raw], dtype="string")})
    # Unspecified access leaves both access flags off
    np.testing.assert_allclose(bathroom_features(listings).iloc[0], expected, equal_nan=True)


def test_facility_features() -> None:
    """Check that absent amenities stay distinct from missing records."""
    listings = pd.DataFrame({"amenities": ['["Elevator","Washer"]', "[]", None]})
    actual = facility_features(listings)
    # Match the advertised labels after normalising case
    assert actual.loc[0, ["has_lift", "has_washer"]].tolist() == [1, 1]
    assert actual.iloc[1].eq(0).all()
    assert actual.iloc[2].isna().all()
