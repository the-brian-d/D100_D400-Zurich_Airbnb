import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline


MODEL_COLOURS = {"GLM": "#286951", "LGBM": "#315c87"}
MODEL_LABELS = {
    "GLM": "GLM",
    "LGBM": "LGBM",
    "Median": "Training-median baseline",
}
FEATURE_LABELS = {
    "accommodates": "Guest capacity",
    "beds": "Beds",
    "bedrooms": "Bedrooms",
    "room_type": "Room type",
    "property_type": "Property type",
    "neighbourhood_cleansed": "Neighbourhood",
    "distance_km": "Distance to Zürich HB (km)",
    "amenity_count": "Amenity count",
    "has_wifi": "Wi-Fi",
    "has_kitchen": "Kitchen",
}


def prediction_figure(predictions: pd.DataFrame) -> Figure:
    """Plot advertised and out-of-fold predicted prices on shared axes."""
    prices = predictions[["price_chf", "predicted_chf"]]
    low, high = prices.min().min(), prices.max().max()
    # Use the same log scale on both axes to show the price tail
    scale = "log" if low > 0 else "symlog"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True, layout="constrained")
    for ax, (model, rows) in zip(axes, predictions.groupby("model", sort=False)):
        ax.scatter(rows["price_chf"], rows["predicted_chf"], s=10, alpha=0.25,
                   color=MODEL_COLOURS[model], linewidths=0)
        ax.plot([low, high], [low, high], "--", color="#6b7280", linewidth=1)
        ax.set(title=MODEL_LABELS[model], xlabel="Advertised nightly price (CHF per night)", xscale=scale, yscale=scale)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Predicted nightly price (CHF per night)")
    fig.suptitle("Advertised nightly prices and out-of-fold predictions")
    return fig


def importance_figure(importance: pd.DataFrame) -> Figure:
    """Compare both models' permutation importance in LightGBM's feature order."""
    values = importance.pivot(index="feature", columns="model", values="mean_mae_increase")
    # Use LightGBM's ranking to order both sets of bars
    values = values.sort_values("LGBM")
    values.index = values.index.map(lambda name: FEATURE_LABELS.get(name, name))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    values.plot.barh(ax=ax, color=MODEL_COLOURS, width=0.75)
    ax.axvline(0, color="#6b7280", linewidth=0.8)
    ax.set(title="Permutation importance across validation folds",
           xlabel="Mean increase in MAE (CHF per night)", ylabel="Feature")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, [MODEL_LABELS[label] for label in labels])
    return fig


def dependence_figure(
    models: dict[str, Pipeline], features: pd.DataFrame, top_features: list[str]
) -> Figure:
    """Plot average model predictions as each selected feature varies."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5), layout="constrained")
    for ax, name in zip(axes.flat, top_features):
        counts = features[name].value_counts()
        numeric = pd.api.types.is_numeric_dtype(features[name])
        # Show common categories and put counts next to their labels
        counts = counts.sort_index() if numeric else counts.head(8)
        if numeric and len(counts) > 20:
            counts = counts.iloc[np.linspace(0, len(counts) - 1, 20, dtype=int)]
        positions = counts.index if numeric else np.arange(len(counts))
        for label, model in models.items():
            # Set the feature to each observed value and average predictions
            average = [model.predict(features.assign(**{name: value})).mean() for value in counts.index]
            colour = MODEL_COLOURS[label]
            if numeric:
                ax.plot(positions, average, "o-", color=colour, label=MODEL_LABELS[label], markersize=4)
            else:
                ax.scatter(average, positions, color=colour, label=MODEL_LABELS[label], s=28)
        ax.set_title(FEATURE_LABELS.get(name, name), fontsize=16)
        ax.tick_params(labelsize=13)
        if numeric:
            ax.set_ylabel("Mean predicted price\n(CHF per night)", fontsize=13)
            ax.scatter(positions, np.full(len(counts), 0.035), s=6 + np.sqrt(counts) * 2,
                       color="#6b7280", alpha=0.6, transform=ax.get_xaxis_transform())
        else:
            ax.set_yticks(positions, [f"{value} (n={count})" for value, count in counts.items()])
            ax.invert_yaxis()
            ax.set_xlabel("Mean predicted price (CHF per night)", fontsize=13)

    legend_ax = axes.flat[-1]
    legend_ax.set_axis_off()
    legend_ax.legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=14)
    fig.suptitle("Partial dependence on training-set listings", fontsize=18)
    return fig
