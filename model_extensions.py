import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import PredefinedSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from model_evaluation import selected_pipelines
from model_training import FEATURE_SETS, add_features, load_folds, make_model
from zurich_airbnb.evaluation_plots import MODEL_LABELS
from zurich_airbnb.feature_engineering import (
    AMENITY_LABELS, BATHROOM_COLUMNS, bathroom_features, facility_features,
)
from zurich_airbnb.split import RANDOM_SEED


GLM, LGBM = "GLM", "LGBM"


def paired_errors(development: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Join both models' out-of-fold absolute errors to the same training listings."""
    predictions = pd.read_csv(path, dtype={"id": str})
    predictions["error"] = predictions["price_chf"].sub(predictions["predicted_chf"]).abs()
    errors = predictions.pivot(index=["id", "fold"], columns="model", values="error").reset_index()
    # Check that the predictions cover the saved training-set rows and nothing else
    columns = ["id", "fold", "host_id", "room_type", "price_chf"]
    paired = development[columns].merge(errors, on=["id", "fold"], how="outer", validate="one_to_one")
    if paired[["host_id", GLM, LGBM]].isna().any().any():
        raise ValueError("Both models need one out-of-fold prediction per training-set listing.")
    return paired


def errors_by_group(errors: pd.DataFrame) -> pd.DataFrame:
    """Summarise absolute errors and squared-error shares by fold, room type and price band."""
    cutoff = errors["price_chf"].quantile(0.95)
    rows = errors.assign(price_band=np.where(errors["price_chf"].ge(cutoff), "Top 5%", "Lower 95%"))
    tables = []
    for group in ("fold", "room_type", "price_band"):
        summary = rows.groupby(group, dropna=False).agg(
            listings=("id", "size"), hosts=("host_id", "nunique"),
            glm_mae_chf=(GLM, "mean"), lgbm_mae_chf=(LGBM, "mean"),
        )
        # Show how much each group contributes to the total squared error
        for model, column in ((GLM, "glm_squared_share"), (LGBM, "lgbm_squared_share")):
            squared = rows[model].pow(2)
            summary[column] = squared.groupby(rows[group], dropna=False).sum() / squared.sum()
        summary["gap_chf"] = summary["lgbm_mae_chf"] - summary["glm_mae_chf"]
        tables.append(summary.rename_axis("group").reset_index().assign(group_type=group))
    return pd.concat(tables, ignore_index=True)


def bootstrap_hosts(errors: pd.DataFrame, repeats: int = 4000) -> pd.DataFrame:
    """Estimate the MAE gap and bootstrap intervals with paired host resamples."""
    grouped = errors.groupby("host_id")
    counts = grouped.size().to_numpy()
    totals = grouped[[GLM, LGBM]].sum().to_numpy()
    gap = totals[:, 1] - totals[:, 0]
    # Draw whole hosts and use the same draw for both models
    draws = np.random.default_rng(RANDOM_SEED).integers(len(counts), size=(repeats, len(counts)))
    rows = []
    for unit, scores, samples in (
        ("Listing", totals.sum(axis=0) / counts.sum(), gap[draws].sum(axis=1) / counts[draws].sum(axis=1)),
        ("Host", (totals / counts[:, None]).mean(axis=0), (gap / counts)[draws].mean(axis=1)),
    ):
        low, high = np.quantile(samples, [0.025, 0.975])
        rows.append({
            "unit": unit, "glm_mae_chf": scores[0], "lgbm_mae_chf": scores[1],
            "gap_chf": scores[1] - scores[0], "lower_95": low, "upper_95": high,
        })
    return pd.DataFrame(rows)


def feature_checks(
    development: pd.DataFrame, models: dict[str, Pipeline], numeric: list[str], categorical: list[str],
    cv: PredefinedSplit,
) -> pd.DataFrame:
    """Compare bathrooms and amenities on fixed models and shared CV folds."""
    # Keep both estimators fixed while changing the input columns
    stages = {"Original": [], "Bathrooms": BATHROOM_COLUMNS, "Amenities": list(AMENITY_LABELS)}
    stages["Both"] = stages["Bathrooms"] + stages["Amenities"]
    results = []
    for name, model in models.items():
        scores = {}
        for stage, extra in stages.items():
            columns = numeric + extra
            pipeline = make_model(clone(model.named_steps["model"]), columns, categorical, scale=name == GLM)
            scores[stage] = -cross_val_score(
                pipeline, development[columns + categorical], development["price_chf"],
                cv=cv, scoring="neg_mean_absolute_error", error_score="raise",
            )
        table = pd.DataFrame(scores).rename_axis("fold")
        table.index = table.index + 1
        # Measure each change against the paired original fold
        long = table.reset_index().melt("fold", var_name="features", value_name="mae_chf")
        long["change_chf"] = long["mae_chf"] - long["fold"].map(table["Original"])
        results.append(long.assign(model=name))
    return pd.concat(results, ignore_index=True)


def spline_model(glm: Pipeline, numeric: list[str], categorical: list[str]) -> Pipeline:
    """Replace the Gamma GLM's linear capacity term with a cubic spline."""
    remaining = [column for column in numeric if column != "accommodates"]
    pipeline = make_model(clone(glm.named_steps["model"]), remaining, categorical)
    # Learn the knot positions and scale the basis within each fold
    capacity = make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=4, degree=3, include_bias=False),
        StandardScaler(),
    )
    pipeline.named_steps["preprocess"].transformers.append(("capacity", capacity, ["accommodates"]))
    return pipeline


def main() -> None:
    """Save the paired bootstrap, subgroup, feature and spline comparisons."""
    results = Path("results")
    selection = json.loads((results / "final_selection.json").read_text(encoding="utf-8"))
    numeric, categorical = FEATURE_SETS[selection["feature_set"]]
    base = load_folds(Path("data"))
    errors = paired_errors(base, results / "validation_predictions.csv")
    development = add_features(base).join(bathroom_features(base)).join(facility_features(base))
    models = selected_pipelines(selection)
    cv = PredefinedSplit(development["fold"].astype(int))
    scores = bootstrap_hosts(errors)
    scores.to_csv(results / "extension_bootstrap.csv", index=False)
    errors_by_group(errors).to_csv(results / "extension_errors.csv", index=False)

    # Compare one additional model without tuning against these folds
    features = development[numeric + categorical]
    target = development["price_chf"]
    spline = spline_model(models[GLM], numeric, categorical)
    with threadpool_limits(limits=1):
        extra = feature_checks(development, models, numeric, categorical, cv)
        spline_mae = -cross_val_score(
            spline, features, target, cv=cv, scoring="neg_mean_absolute_error", error_score="raise",
        )
        original = extra.loc[extra["model"].eq(GLM) & extra["features"].eq("Original"), "mae_chf"]
        spline_table = pd.DataFrame({
            "fold": np.arange(1, cv.get_n_splits() + 1),
            "original_mae_chf": original.to_numpy(),
            "spline_mae_chf": spline_mae, "change_chf": spline_mae - original.to_numpy(),
        })
    extra.to_csv(results / "extension_features.csv", index=False)
    spline_table.to_csv(results / "extension_spline.csv", index=False)
    print("MAE from pooled out-of-fold predictions (CHF per night)")
    shown = scores.assign(unit=scores["unit"].map({"Listing": "Listing-weighted", "Host": "Host-weighted"}))
    print(shown.rename(columns={
        "unit": "Weighting", "glm_mae_chf": "GLM MAE", "lgbm_mae_chf": "LGBM MAE",
        "gap_chf": "MAE difference (LGBM minus GLM)", "lower_95": "95% bootstrap lower",
        "upper_95": "95% bootstrap upper",
    }).round(2).to_string(index=False))
    print("Mean CV MAE (CHF per night)")
    print(extra.groupby(["features", "model"])["mae_chf"].mean().unstack().rename(columns=MODEL_LABELS).round(2).to_string())
    # Use the same fold SD as the baseline and grid searches
    print(f"Gamma GLM with a capacity spline, mean CV MAE: CHF {spline_mae.mean():.2f} per night")
    print(f"SD across folds: CHF {spline_mae.std(ddof=0):.2f} per night")


if __name__ == "__main__":
    main()
