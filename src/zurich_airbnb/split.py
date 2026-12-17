from random import Random

import pandas as pd


RANDOM_SEED = 9999
SPLIT_LABELS = {"development": "Training set", "test": "Test set"}


def assign_holdout(
    listings: pd.DataFrame, *, random_state: int = RANDOM_SEED, test_share: float = 0.20
) -> pd.DataFrame:
    """Assign whole hosts to a test set close to the requested share of listings."""
    if not 0 < test_share < 1:
        raise ValueError("test_share must be between zero and one.")
    if listings["host_id"].isna().any():
        raise ValueError("Every listing needs a host ID.")
    host_sizes = listings.groupby("host_id").size()
    # Sort first so the seeded split is independent of row order
    hosts = sorted(host_sizes.index)
    if host_sizes.size < 2:
        raise ValueError("At least two hosts are needed to create the test set.")
    Random(random_state).shuffle(hosts)

    target_rows = len(listings) * test_share
    test_sizes = host_sizes.loc[hosts].cumsum().iloc[:-1]
    # On a tie, hold out fewer hosts
    test_host_count = (test_sizes - target_rows).abs().argmin() + 1
    test_hosts = set(hosts[:test_host_count])
    split = listings["host_id"].map(
        lambda host: "test" if host in test_hosts else "development"
    )
    assignments = listings[["id", "host_id"]].assign(split=split)
    return assignments.sort_values("id", ignore_index=True)
