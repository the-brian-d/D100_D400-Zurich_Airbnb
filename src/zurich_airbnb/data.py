import json
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "id", "host_id", "price", "last_scraped", "room_type", "property_type",
    "neighbourhood_cleansed", "number_of_reviews", "latitude", "longitude",
    "accommodates", "beds", "bedrooms", "bathrooms", "bathrooms_text",
    "amenities", "review_scores_rating",
}


def load_data(path: Path | str = "data/ZRH_listings.csv") -> pd.DataFrame:
    """Load the raw listing snapshot and check the required columns."""
    # Read IDs and prices as text before validating them
    listings = pd.read_csv(path, dtype=dict.fromkeys(("id", "host_id", "price"), "string"))
    missing = REQUIRED_COLUMNS.difference(listings.columns)
    if missing:
        raise ValueError(f"Missing listing columns: {', '.join(sorted(missing))}")
    return listings


def audit_prices(listings: pd.DataFrame) -> pd.DataFrame:
    """Return each listing's numeric CHF price and an audit status."""
    raw = listings["price"].str.strip().fillna("")
    # The export uses $ for prices in CHF
    valid_format = raw.str.fullmatch(
        r"\$?[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?",
        na=False,
    )
    amount = pd.to_numeric(
        raw.where(valid_format).str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    ).astype("float64")
    # Give blank prices their own status
    status = pd.Series("usable", index=listings.index, dtype="string")
    status.loc[amount.isna()] = "unparseable"
    status.loc[amount.eq(0)] = "zero"
    status.loc[amount.lt(0)] = "negative"
    status.loc[raw.eq("")] = "blank"
    return pd.DataFrame({"price_chf": amount, "price_status": status})


def prepare_listings(
    listings: pd.DataFrame, prices: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep usable prices and return counts before and after cleaning."""
    # Check row alignment before attaching the parsed prices
    if not prices.index.equals(listings.index):
        raise ValueError("The price audit must be aligned with the listing rows.")
    for column in ("id", "host_id"):
        if listings[column].str.strip().fillna("").eq("").any():
            raise ValueError(f"Blank {column} values need to be resolved.")
    if listings["id"].duplicated().any():
        raise ValueError("Duplicate listing IDs need to be resolved.")

    usable = prices["price_status"].eq("usable")
    prepared = listings.loc[usable].drop(columns="price").assign(
        price_chf=prices.loc[usable, "price_chf"]
    )
    log = pd.DataFrame(
        {
            "stage": ["Raw snapshot", "Keep listings with a usable price"],
            "listings": [len(listings), len(prepared)],
            "hosts": [listings["host_id"].nunique(), prepared["host_id"].nunique()],
            "rows_removed": [0, len(listings) - len(prepared)],
        }
    ).set_index("stage")
    return prepared, log


def unmatched_neighbourhoods(
    listings: pd.DataFrame, path: Path | str = "data/neighbourhoods.geojson"
) -> list[str]:
    """Return the listing neighbourhoods missing from the boundary file."""
    with Path(path).open(encoding="utf-8-sig") as source:
        boundaries = json.load(source)
    # Compare names only where the listing has a neighbourhood
    names = {feature["properties"]["neighbourhood"] for feature in boundaries["features"]}
    return sorted(set(listings["neighbourhood_cleansed"].dropna()) - names)
