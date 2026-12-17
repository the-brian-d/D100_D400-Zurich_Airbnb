import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from model_training import FEATURE_SETS, add_features, load_folds, load_split, model_specs
from zurich_airbnb.evaluation_plots import MODEL_LABELS, dependence_figure, importance_figure, prediction_figure
from zurich_airbnb.split import RANDOM_SEED


matplotlib.use("Agg")

MEDIAN = "Median"


def select_models(results_dir: Path) -> dict[str, Any]:
    """Read the selected settings and record the model with the lowest mean CV MAE."""
    tuning = pd.read_csv(results_dir / "tuning_cv.csv")
    selected = tuning.loc[tuning["selected"]].set_index("model")
    feature_set = selected["feature_set"].unique().item()
    # Read each setting back with the type used in the search
    settings = {
        name: {
            param: next(value for value in values if value == selected.loc[name, param.removeprefix("model__")])
            for param, values in grid.items()
        }
        for name, (_, grid) in model_specs(feature_set).items()
    }
    return {
        "seed": RANDOM_SEED,
        "feature_set": feature_set,
        "criterion": "mean CV MAE",
        "preferred_model": selected["mean_test_mae"].idxmin(),
        "validation_mae_chf": selected["mean_test_mae"].to_dict(),
        "settings": settings,
    }


def selected_pipelines(selection: dict[str, Any]) -> dict[str, Pipeline]:
    """Rebuild both pipelines using the settings chosen during tuning."""
    # Use the same preprocessing and model defaults as the search
    return {
        name: model.set_params(**selection["settings"][name])
        for name, (model, _) in model_specs(selection["feature_set"]).items()
    }


def evaluate_folds(
    models: dict[str, Pipeline], development: pd.DataFrame, features: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return out-of-fold predictions and permutation importance for both models."""
    cv = PredefinedSplit(development["fold"].astype(int))
    target = development["price_chf"]
    predictions, importances = [], []
    with threadpool_limits(limits=1):
        for label, model in models.items():
            rows = development[["id", "fold", "room_type", "neighbourhood_cleansed", "price_chf"]].copy()
            rows["model"] = label
            rows["predicted_chf"] = np.nan
            for train, validation in cv.split():
                fitted = clone(model).fit(features.iloc[train], target.iloc[train])
                x_val, y_val = features.iloc[validation], target.iloc[validation]
                rows.loc[rows.index[validation], "predicted_chf"] = fitted.predict(x_val)
                # Permute each original feature so each category counts as one feature
                shuffled = permutation_importance(
                    fitted, x_val, y_val, scoring="neg_mean_absolute_error",
                    n_repeats=10, random_state=RANDOM_SEED,
                )
                importances.append(pd.DataFrame({
                    "model": label, "feature": features.columns, "increase": shuffled.importances_mean,
                }))
            predictions.append(rows)
    # Give each fold the same weight after averaging its shuffles
    importance = pd.concat(importances).groupby(["model", "feature"], as_index=False).agg(
        mean_mae_increase=("increase", "mean"), fold_sd=("increase", "std"),
    ).sort_values(["model", "mean_mae_increase"], ascending=[True, False])
    return pd.concat(predictions, ignore_index=True), importance


def summarise_errors(predictions: pd.DataFrame, upper_price: float) -> pd.DataFrame:
    """Summarise absolute and signed errors above and below the price cutoff."""
    # Positive residuals mean the model predicted too low
    rows = predictions.assign(
        residual_chf=predictions["price_chf"] - predictions["predicted_chf"],
        price_band=np.where(predictions["price_chf"].ge(upper_price), "Top 5%", "Lower 95%"),
    )
    rows["absolute_error_chf"] = rows["residual_chf"].abs()
    table = rows.groupby(["model", "price_band"], as_index=False).agg(
        listings=("id", "size"), mean_residual_chf=("residual_chf", "mean"),
        mae_chf=("absolute_error_chf", "mean"),
    )
    return table.rename(columns={"price_band": "group"}).assign(group_type="price_band")


def run_validation(data_dir: Path, results_dir: Path, figures_dir: Path) -> None:
    """Save the out-of-fold results, interpretation plots and final model choice."""
    selection = select_models(results_dir)
    numeric, categorical = FEATURE_SETS[selection["feature_set"]]
    development = add_features(load_folds(data_dir))
    features = development[numeric + categorical]
    models = selected_pipelines(selection)
    predictions, importance = evaluate_folds(models, development, features)
    # Check that the out-of-fold errors match the selected tuning rows
    errors = predictions["price_chf"].sub(predictions["predicted_chf"]).abs()
    by_fold = predictions.assign(error=errors).groupby(["model", "fold"])["error"].mean()
    for model, mae in by_fold.groupby(level="model").mean().items():
        if not np.isclose(mae, selection["validation_mae_chf"][model]):
            raise ValueError(f"{model} mean CV MAE differs from the tuning run.")

    top_features = importance.loc[importance["model"].eq("LGBM")].head(5)["feature"].tolist()
    # Fit on the full training set for the partial dependence plots
    with threadpool_limits(limits=1):
        fitted = {
            name: model.fit(features, development["price_chf"]) for name, model in models.items()
        }
        dependence = dependence_figure(fitted, features, top_features)
    figures_dir.mkdir(parents=True, exist_ok=True)
    prediction_figure(predictions).savefig(figures_dir / "predicted_vs_actual.png", dpi=180)
    importance_figure(importance).savefig(figures_dir / "permutation_importance.png", dpi=180)
    dependence.savefig(figures_dir / "partial_dependence.png", dpi=180)

    predictions.to_csv(results_dir / "validation_predictions.csv", index=False)
    importance.to_csv(results_dir / "permutation_importance.csv", index=False)
    summaries = summarise_errors(predictions, development["price_chf"].quantile(0.95))
    summaries.to_csv(results_dir / "validation_errors.csv", index=False)
    selection["partial_dependence_features"] = top_features
    (results_dir / "final_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Preferred model by mean CV MAE: {MODEL_LABELS[selection['preferred_model']]}")


def run_holdout(data_dir: Path, results_dir: Path) -> None:
    """Refit both models and the median baseline on training data and score the test set."""
    selection = json.loads((results_dir / "final_selection.json").read_text(encoding="utf-8"))
    numeric, categorical = FEATURE_SETS[selection["feature_set"]]
    columns = numeric + categorical
    development = add_features(load_folds(data_dir))
    holdout = add_features(load_split(data_dir, "test"))
    if set(development["host_id"]) & set(holdout["host_id"]):
        raise ValueError("A host is present in both the training and test sets.")
    models = selected_pipelines(selection)
    actual = holdout["price_chf"]
    richest = actual.idxmax()
    scores, tail = [], []
    # Refit on the full training set before evaluating the test set
    with threadpool_limits(limits=1):
        fitted = {
            label: model.fit(development[columns], development["price_chf"])
            for label, model in models.items()
        }
        predictions = {label: model.predict(holdout[columns]) for label, model in fitted.items()}
    # Fit the baseline on training-set prices and keep the richest listing in both metrics
    predictions = {MEDIAN: np.full(len(holdout), development["price_chf"].median()), **predictions}
    for label, predicted in predictions.items():
        scores.append({
            "model": label, "preferred": label == selection["preferred_model"],
            "listings": len(holdout), "hosts": holdout["host_id"].nunique(),
            "mae_chf": mean_absolute_error(actual, predicted),
            "rmse_chf": root_mean_squared_error(actual, predicted),
        })
        squared = actual.sub(predicted).pow(2)
        tail.append({
            "model": label, "max_price_chf": actual.loc[richest],
            "prediction_chf": predicted[actual.index.get_loc(richest)],
            "squared_error_share": squared.loc[richest] / squared.sum() if squared.sum() else 0.0,
        })
    table = pd.DataFrame(scores)
    table.to_csv(results_dir / "holdout_metrics.csv", index=False)
    pd.DataFrame(tail).to_csv(results_dir / "holdout_tail.csv", index=False)
    shown = table.assign(model=table["model"].replace(MODEL_LABELS))
    print(shown.rename(columns={
        "mae_chf": "Test MAE (CHF per night)", "rmse_chf": "Test RMSE (CHF per night)",
    }).round(2).to_string(index=False))


def main() -> None:
    """Run validation or evaluate the saved model configurations on the test set."""
    parser = ArgumentParser()
    parser.add_argument("stage", choices=("validation", "holdout"))
    # Save the model choice during CV for test evaluation
    if parser.parse_args().stage == "validation":
        run_validation(Path("data"), Path("results"), Path("figures"))
    else:
        run_holdout(Path("data"), Path("results"))


if __name__ == "__main__":
    main()
