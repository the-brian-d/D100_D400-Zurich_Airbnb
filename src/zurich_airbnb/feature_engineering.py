import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer


HB_LATITUDE = 47.37817
HB_LONGITUDE = 8.54018
AMENITY_COLUMNS = ["amenity_count", "has_wifi", "has_kitchen"]
BATHROOM_COLUMNS = ["bathroom_count", "shared_bath", "private_bath"]
AMENITY_LABELS = {
    "has_lift": "elevator",
    "has_washer": "washer",
    "has_workspace": "dedicated workspace",
    "has_air_conditioning": "air conditioning",
    "has_free_parking": "free parking on premises",
}


def hb_distance_km(listings: pd.DataFrame) -> pd.Series:
    """Return great-circle distance to Zürich HB, leaving invalid coordinates missing."""
    latitude = listings["latitude"]
    longitude = listings["longitude"]
    # Leave the distance missing when coordinates are invalid
    valid = latitude.between(-90, 90) & longitude.between(-180, 180)
    lat, lon = np.radians(latitude.where(valid)), np.radians(longitude.where(valid))
    hb_lat, hb_lon = np.radians([HB_LATITUDE, HB_LONGITUDE])
    a = np.sin((lat - hb_lat) / 2) ** 2
    a += np.cos(lat) * np.cos(hb_lat) * np.sin((lon - hb_lon) / 2) ** 2
    # Use Earth's mean radius in kilometres
    return (2 * 6371 * np.arcsin(np.sqrt(a.clip(0, 1)))).rename("distance_km")


def amenity_labels(raw: object) -> set[str] | None:
    """Normalise a listing's amenity labels and flag unreadable records as missing."""
    # Keep missing or unreadable records separate from an empty list
    try:
        labels = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        labels = None
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        return None
    return {label.strip().casefold().replace("wi-fi", "wifi") for label in labels if label.strip()}


def amenity_values(raw: object) -> tuple[float, float, float]:
    """Count distinct amenities and indicate whether Wi-Fi and a kitchen are listed."""
    names = amenity_labels(raw)
    if names is None:
        return (np.nan, np.nan, np.nan)
    # Count pocket Wi-Fi and speed labels as Wi-Fi
    wifi = any(
        name in {"wifi", "pocket wifi"} or name.startswith(("wifi ", "fast wifi "))
        for name in names
    )
    return (len(names), int(wifi), int("kitchen" in names))


def amenity_features(listings: pd.DataFrame) -> pd.DataFrame:
    """Expand the amenity labels into three features in listing order."""
    # Keep the listing index so the features join back to the right rows
    rows = listings["amenities"].map(amenity_values)
    return pd.DataFrame(rows.tolist(), index=listings.index, columns=AMENITY_COLUMNS, dtype=float)


def bathroom_features(listings: pd.DataFrame) -> pd.DataFrame:
    """Parse bathroom counts and retain whether access was stated."""
    labels = listings["bathrooms_text"].str.strip().str.casefold()
    parts = labels.str.extract(r"^(?:(\d+(?:\.\d+)?)\s+)?(?:(shared|private)\s+)?(half[- ]bath|baths?)$")
    # Keep an explicit zero and leave unreadable labels missing
    count = pd.to_numeric(parts[0]).mask(parts[2].isin(["half-bath", "half bath"]), 0.5)
    access = parts[1].fillna("")
    return pd.DataFrame({
        "bathroom_count": count,
        "shared_bath": access.eq("shared").astype(float).where(count.notna()),
        "private_bath": access.eq("private").astype(float).where(count.notna()),
    })


def facility_features(listings: pd.DataFrame) -> pd.DataFrame:
    """Flag the five follow-up amenities, preserving missing amenity records."""
    records = listings["amenities"].map(amenity_labels)
    # An unreadable record gives missing flags and a valid empty record gives zeros
    return pd.DataFrame({
        column: records.map(lambda names: float(label in names) if names is not None else np.nan)
        for column, label in AMENITY_LABELS.items()
    })


class AmenityTransformer(FunctionTransformer):
    """Apply the amenity parser to a DataFrame containing the amenities column."""

    def __init__(self) -> None:
        """Apply the amenity parser to a DataFrame with named columns."""
        # Keep the DataFrame so the parser can select amenities by name
        super().__init__(func=amenity_features, validate=False)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return the three feature names produced by the parser."""
        # Each input row always gives the same three features
        return np.asarray(AMENITY_COLUMNS, dtype=object)
