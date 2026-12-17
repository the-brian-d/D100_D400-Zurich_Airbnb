from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold, PredefinedSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from zurich_airbnb.evaluation_plots import MODEL_LABELS
from zurich_airbnb.feature_engineering import AMENITY_COLUMNS, amenity_features, hb_distance_km
from zurich_airbnb.split import RANDOM_SEED


NUMERIC = ["accommodates", "bedrooms", "beds"]
CATEGORICAL = ["room_type", "property_type"]
LOCATION = CATEGORICAL + ["neighbourhood_cleansed"]
DISTANCE = NUMERIC + ["distance_km"]
FEATURE_SETS = {
    "Property": (NUMERIC, CATEGORICAL),
    "Neighbourhood": (NUMERIC, LOCATION),
    "Distance": (DISTANCE, LOCATION),
    "Amenities": (DISTANCE + AMENITY_COLUMNS, LOCATION),
}


def load_split(data_dir: Path, subset: str = "development") -> pd.DataFrame:
    """Read the prepared listings for one saved split, in listing ID order."""
    listings = pd.read_parquet(data_dir / "listings_clean.parquet")
    split = pd.read_parquet(data_dir / "split_v1.parquet")
    # Match both IDs so the saved assignments stay tied to the same hosts
    return listings.merge(
        split.loc[split["split"].eq(subset), ["id", "host_id"]],
        on=["id", "host_id"],
        validate="one_to_one",
    ).sort_values("id", ignore_index=True)


def load_folds(data_dir: Path) -> pd.DataFrame:
    """Load the training set and check that each host stays in one CV fold."""
    development = load_split(data_dir)
    folds = pd.read_parquet(data_dir / "folds_v1.parquet")
    development = development.merge(folds, on=["id", "host_id"], how="outer", validate="one_to_one")
    # Check that every listing has a fold and each host stays together
    if (
        development[["fold", "price_chf"]].isna().any().any()
        or set(development["fold"]) != {1, 2, 3, 4, 5}
        or development.groupby("host_id")["fold"].nunique().gt(1).any()
    ):
        raise ValueError("Saved folds must cover the training-set listings and keep hosts together.")
    return development


def add_features(listings: pd.DataFrame) -> pd.DataFrame:
    """Add station distance and the original amenity features for each listing."""
    # These features can be calculated independently for each listing
    return listings.join(amenity_features(listings)).assign(distance_km=hb_distance_km(listings))


def make_model(
    model: BaseEstimator, numeric: list[str], categorical: list[str], *, scale: bool = True
) -> Pipeline:
    """Build a pipeline that fits preprocessing and the estimator together."""
    imputer = SimpleImputer(strategy="median")
    # Standardise the Gamma GLM predictors and give LightGBM named columns
    numbers = make_pipeline(imputer, StandardScaler()) if scale else imputer
    preprocessing = make_column_transformer(
        (numbers, numeric),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=scale), categorical),
    )
    if not scale:
        preprocessing.set_output(transform="pandas")
    return Pipeline([("preprocess", preprocessing), ("model", model)])


def run_baselines(data_dir: Path = Path("data")) -> pd.DataFrame:
    """Save the grouped folds and score the training median on each validation fold."""
    development = load_split(data_dir)
    features = development[NUMERIC + CATEGORICAL]
    target = development["price_chf"]
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds = list(splitter.split(features, target, groups=development["host_id"]))

    assignments = development[["id", "host_id"]].copy()
    scores = []
    for number, (train, validation) in enumerate(folds, start=1):
        assignments.loc[validation, "fold"] = number
        # Estimate the constant price from the training portion
        errors = target.iloc[validation].sub(target.iloc[train].median())
        scores.append((errors.abs().mean(), errors.pow(2).mean() ** 0.5))
    assignments["fold"] = assignments["fold"].astype(int)
    assignments.to_parquet(data_dir / "folds_v1.parquet", index=False)
    return pd.DataFrame(
        scores, columns=["mae_chf", "rmse_chf"],
        index=pd.RangeIndex(1, len(folds) + 1, name="fold"),
    )


def compare_features(development: pd.DataFrame, cv: PredefinedSplit) -> pd.DataFrame:
    """Compare successive feature sets with a fixed Gamma GLM on the same folds."""
    # Keep the estimator and penalty fixed so only the features vary
    target = development["price_chf"]
    scores = {}
    for name, (numeric, categorical) in FEATURE_SETS.items():
        model = make_model(GammaRegressor(alpha=0.1, max_iter=1000), numeric, categorical)
        scores[name] = -cross_val_score(
            model, development[numeric + categorical], target, cv=cv,
            scoring="neg_mean_absolute_error", error_score="raise",
        )
    return pd.DataFrame(scores, index=pd.RangeIndex(1, cv.get_n_splits() + 1, name="fold"))


def model_specs(feature_set: str) -> dict[str, tuple[Pipeline, dict[str, list[float]]]]:
    """Return the two pipelines and their hyperparameter grids for a feature set."""
    from glum import GeneralizedLinearRegressor
    from lightgbm import LGBMRegressor

    numeric, categorical = FEATURE_SETS[feature_set]
    # Use absolute-error loss for LightGBM to match the selection metric
    return {
        "GLM": (
            make_model(
                GeneralizedLinearRegressor(family="gamma", link="log", max_iter=1000, random_state=RANDOM_SEED),
                numeric, categorical,
            ),
            {"model__alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
             "model__l1_ratio": [0, 0.25, 0.5, 0.75]},
        ),
        "LGBM": (
            make_model(
                LGBMRegressor(objective="regression_l1", random_state=RANDOM_SEED, n_jobs=1, verbosity=-1),
                numeric, categorical, scale=False,
            ),
            {"model__learning_rate": [0.03, 0.07, 0.12], "model__n_estimators": [100, 250],
             "model__num_leaves": [7, 15, 31], "model__min_child_weight": [0.001, 40]},
        ),
    }


def tune_models(
    development: pd.DataFrame, cv: PredefinedSplit, feature_set: str
) -> pd.DataFrame:
    """Score each grid candidate and mark the settings with the lowest mean CV MAE."""
    numeric, categorical = FEATURE_SETS[feature_set]
    # Select by mean CV MAE and retain RMSE to show the cost of large errors
    tables = []
    for name, (model, grid) in model_specs(feature_set).items():
        search = GridSearchCV(
            model, grid, cv=cv, refit=False, error_score="raise",
            scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
        )
        with threadpool_limits(limits=1):
            search.fit(development[numeric + categorical], development["price_chf"])
        runs = pd.DataFrame(search.cv_results_).filter(
            regex=r"^(param_|(?:split[0-9]+|mean|std)_test_)"
        )
        runs.columns = runs.columns.str.replace("param_model__", "", regex=False)
        signed = runs.columns.str.match(r"^(split[0-9]+|mean)_test_")
        runs.loc[:, signed] *= -1
        # On a tie, take the first candidate in the grid
        runs["selected"] = False
        runs.loc[runs["mean_test_mae"].idxmin(), "selected"] = True
        runs.insert(0, "feature_set", feature_set)
        runs.insert(0, "model", name)
        tables.append(runs)
    return pd.concat(tables, ignore_index=True)


def run_comparison(data_dir: Path = Path("data"), results_dir: Path = Path("results")) -> None:
    """Save the feature comparison and tune both models on the best feature set."""
    development = add_features(load_folds(data_dir))
    # Keep fold membership fixed when adding features
    cv = PredefinedSplit(development["fold"].astype(int))

    results_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        scores = compare_features(development, cv)
    changes = scores.diff(axis="columns").iloc[:, 1:].add_prefix("change_")
    scores.join(changes).to_csv(results_dir / "feature_cv.csv")
    feature_set = str(scores.mean().idxmin())
    shown = scores.rename(columns={"Property": "Property-only"})
    print("Validation-fold MAE (CHF per night)", flush=True)
    print(shown.round(2).to_string(), flush=True)
    print(shown.mean().round(2).rename("Mean CV MAE").to_string(), flush=True)

    tuning = tune_models(development, cv, feature_set)
    tuning.to_csv(results_dir / "tuning_cv.csv", index=False)
    selected = tuning.loc[tuning["selected"]].dropna(axis=1, how="all")
    print("\nSelected models (errors in CHF per night)")
    shown = selected.drop(columns=selected.filter(regex=r"^split[0-9]+_").columns)
    shown = shown.assign(model=shown["model"].replace(MODEL_LABELS), feature_set=shown["feature_set"].replace({"Property": "Property-only"}))
    print(shown.rename(columns={
        "mean_test_mae": "Mean CV MAE", "std_test_mae": "CV MAE SD",
        "mean_test_rmse": "Mean CV RMSE", "std_test_rmse": "CV RMSE SD",
    }).to_string(index=False))


def main() -> None:
    """Run the training-median baseline or the feature and hyperparameter searches."""
    parser = ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    # Keep the original baseline command available
    if parser.parse_args().compare:
        run_comparison()
        return
    scores = run_baselines()
    results = Path("results")
    results.mkdir(exist_ok=True)
    scores.to_csv(results / "baseline_cv.csv")
    print("Training-median baseline (CHF per night)")
    print(scores.rename(columns={"mae_chf": "MAE", "rmse_chf": "RMSE"}).round(2).to_string())
    print(f"Mean CV MAE: {scores.mae_chf.mean():.2f} ± {scores.mae_chf.std(ddof=0):.2f}")
    print(f"Mean CV RMSE: {scores.rmse_chf.mean():.2f}")


if __name__ == "__main__":
    main()
