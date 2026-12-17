import json
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import PercentFormatter

from zurich_airbnb.feature_engineering import HB_LATITUDE, hb_distance_km


PROPERTY_COUNTS = {"accommodates": "Guest capacity", "bedrooms": "Bedrooms", "beds": "Beds"}


def review_activity(reviews: pd.Series) -> pd.Series:
    """Group listings by review activity and preserve missing review counts."""
    # Keep missing review counts separate from zero reviews
    activity = reviews.gt(0).map({True: "At least one review", False: "No reviews"})
    return activity.where(reviews.notna(), "Unknown")


def price_coverage(group: pd.Series, price_status: pd.Series) -> pd.DataFrame:
    """Count listings and usable prices within each group."""
    prices = pd.DataFrame({"group": group, "usable": price_status.eq("usable")})
    # Give missing group labels their own row
    summary = prices.groupby("group", dropna=False).agg(
        listings=("usable", "size"), usable=("usable", "sum")
    )
    summary["usable_pct"] = (100 * summary["usable"] / summary["listings"]).round(1)
    return summary.sort_values("listings", ascending=False)


def price_coverage_figure(activity: pd.Series, status: pd.Series) -> Figure:
    """Plot usable-price rates for raw listings by review activity."""
    coverage = price_coverage(activity, status)
    fig, ax = plt.subplots(figsize=(8, 1.8), layout="constrained")
    bars = ax.barh(coverage.index, coverage["usable_pct"], color="#315c87", height=0.56)
    # Show each denominator alongside the share that entered the sample
    labels = [f"{row.usable_pct:.1f}% (n={row.listings:,})" for row in coverage.itertuples()]
    ax.bar_label(bars, labels=labels, padding=5, fontsize=11)
    ax.set(xlim=(0, 100), xlabel="Raw-snapshot listings with a usable price")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def price_figure(development: pd.DataFrame) -> Figure:
    """Plot nightly prices overall and by room type on log-scaled price axes."""
    fig, (histogram, by_room) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    prices = development["price_chf"]
    # Use equal-width bins on the log scale so the tail stays visible
    bins = np.geomspace(prices.min(), prices.max(), num=41)
    histogram.hist(prices, bins=bins, color="#315c87")
    histogram.set(title="Nightly price", xlabel="Advertised nightly price (CHF per night)", ylabel="Listings", xscale="log")

    # Use a log scale to show the spread despite the long price tail
    groups = list(development.groupby("room_type")["price_chf"])
    by_room.boxplot(
        [prices for _, prices in groups],
        orientation="horizontal",
        tick_labels=[f"{room} (n={len(prices):,})" for room, prices in groups],
    )
    by_room.set(title="Nightly price by room type", xlabel="Advertised nightly price (CHF per night)", xscale="log")
    fig.suptitle("Training-set listings")
    return fig


def price_correlations(training: pd.DataFrame) -> pd.DataFrame:
    """Compare each property count with advertised nightly price using Spearman's rho."""
    counts = training[list(PROPERTY_COUNTS)].rename(columns=PROPERTY_COUNTS)
    # Use the available listings for each pair before imputing any missing values
    prices = training["price_chf"]
    return pd.DataFrame({
        "Listings": counts.loc[prices.notna()].count(),
        "Spearman’s ρ": counts.corrwith(prices, method="spearman").round(3),
    })


def property_price_figure(training: pd.DataFrame) -> Figure:
    """Show the median and middle half of prices for each property count."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, layout="constrained")
    # Pool sparse counts only for the plot
    for ax, (column, title), limit in zip(axes, PROPERTY_COUNTS.items(), (7, 4, 5)):
        groups = training.groupby(training[column].clip(upper=limit))["price_chf"]
        quartiles = groups.quantile([0.25, 0.5, 0.75]).unstack()
        labels = [f"{n:g}{'+' if n == limit else ''}  (n={size:,})" for n, size in groups.size().items()]
        rows = range(len(labels))
        ax.hlines(rows, quartiles[0.25], quartiles[0.75], color="#315c87", linewidth=2)
        ax.scatter(quartiles[0.5], rows, color="#315c87", zorder=3)
        ax.set_yticks(rows, labels)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlim(left=0)
    fig.suptitle("Training-set prices by property characteristic")
    fig.supxlabel("Advertised nightly price (CHF per night)")
    return fig


def station_prices(training: pd.DataFrame) -> pd.DataFrame:
    """Summarise prices in one-kilometre bands around Zürich Hauptbahnhof."""
    # A listing exactly 1 km away falls in the 1–2 km band
    bands = np.floor(hb_distance_km(training))
    summary = training.groupby(bands)["price_chf"].agg(["size", "median"])
    summary.index = pd.Index([f"{km:g}–{km + 1:g}" for km in summary.index], name="Distance (km)")
    return summary.rename(columns={"size": "Listings", "median": "Median price (CHF per night)"})


def neighbourhood_summary(data_dir: Path = Path("data")) -> pd.DataFrame:
    """Count training-set listings and compute median price by neighbourhood."""
    # Join to the saved split so the summaries use training-set prices only
    with duckdb.connect() as db:
        return db.execute(
            "SELECT l.neighbourhood_cleansed AS neighbourhood, "
            "count(*) AS listings, median(l.price_chf) AS median_chf "
            "FROM read_parquet(?) AS l "
            "JOIN read_parquet(?) AS s USING (id, host_id) "
            "WHERE s.split = 'development' "
            "GROUP BY l.neighbourhood_cleansed "
            "ORDER BY listings DESC, neighbourhood",
            [str(data_dir / "listings_clean.parquet"), str(data_dir / "split_v1.parquet")],
        ).df()


def neighbourhood_figure(
    summary: pd.DataFrame, path: Path = Path("data/neighbourhoods.geojson")
) -> Figure:
    """Map neighbourhood median prices beside their listing counts."""
    with path.open(encoding="utf-8-sig") as source:
        features = json.load(source)["features"]
    paths = []
    for feature in features:
        name = feature["properties"]["neighbourhood"]
        geometry = feature["geometry"]
        polygons = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polygons = [polygons]
        for polygon in polygons:
            outline = PlotPath.make_compound_path(*(PlotPath(ring, closed=True) for ring in polygon))
            paths.append((name, outline))

    names = list(dict.fromkeys(name for name, _ in paths))
    values = summary.set_index("neighbourhood").reindex(names)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, metric, title, colour in zip(
        axes, ("median_chf", "listings"), ("Median advertised price (CHF per night)", "Listing count"),
        ("viridis", "Blues"),
    ):
        series = values[metric]
        # Empty areas have zero listings and an undefined median price
        if metric == "listings":
            series = series.fillna(0)
        scale = ScalarMappable(norm=Normalize(series.min(), series.max()), cmap=colour)
        for name, outline in paths:
            value = series.get(name, np.nan)
            fill = scale.to_rgba(value) if pd.notna(value) else "lightgrey"
            ax.add_patch(PathPatch(outline, facecolor=fill, edgecolor="white", linewidth=0.5))
        ax.autoscale_view()
        # Adjust the map for the shorter length of a degree of longitude in Zürich
        ax.set_aspect(1 / np.cos(np.radians(HB_LATITUDE)))
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(scale, ax=ax, shrink=0.75)
    fig.suptitle("Training-set listings by neighbourhood")
    return fig
