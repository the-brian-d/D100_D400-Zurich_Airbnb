from pathlib import Path

import pandas as pd

from zurich_airbnb.data import audit_prices, load_data, prepare_listings
from zurich_airbnb.split import SPLIT_LABELS, assign_holdout


def write_preparation(
    listings: pd.DataFrame, prices: pd.DataFrame, data_dir: Path = Path("data")
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Save the cleaned listings and test assignment, and return the cleaning counts."""
    prepared, cleaning_log = prepare_listings(listings, prices)
    # Assign the test set after filtering to usable prices
    assignments = assign_holdout(prepared)
    prepared.to_parquet(data_dir / "listings_clean.parquet", index=False)
    assignments.to_parquet(data_dir / "split_v1.parquet", index=False)
    return prepared, assignments, cleaning_log


def main() -> None:
    """Prepare the dataset and print listing and host counts by split."""
    listings = load_data()
    _, assignments, cleaning_log = write_preparation(listings, audit_prices(listings))
    # Count distinct hosts because a host may have several listings
    split = assignments.groupby("split").agg(listings=("id", "size"), hosts=("host_id", "nunique"))
    print(cleaning_log.to_string(), split.rename(index=SPLIT_LABELS).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
