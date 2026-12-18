# Zürich Airbnb price prediction

This project compares a Gamma GLM and LightGBM for predicting advertised nightly prices in CHF for listings from unseen hosts.

## Instructions

Install [Pixi](https://pixi.sh/) and open a terminal in the folder containing `pixi.toml`. The submission includes both inputs from the [Inside Airbnb Zürich snapshot](https://insideairbnb.com/get-the-data/) dated 25 September 2026.

- `data/ZRH_listings.csv` contains the detailed listings
- `data/neighbourhoods.geojson` contains the neighbourhood boundaries

For a GitHub checkout, download the same Zürich snapshot, unzip the detailed listings and save the two files at the paths above. The submission ZIP already includes both files.

Run the full analysis with these two commands.

    pixi install --locked
    pixi run --locked reproduce

The first command installs the locked environment. The second installs the local Python package, prepares the data, runs the notebook, trains and evaluates the models, then runs the tests. It recreates `data/listings_clean.parquet`, the test split and the five CV folds from the raw files.

The charts and summary tables are included in the repository. Listing-level predictions stay local.

Open `eda_cleaning.ipynb` to view the saved tables and plots. Each run writes a fresh copy to `eda_cleaning.executed.ipynb`. The model tables are in `results/` and the plots are in `figures/`. See `results/holdout_metrics.csv` for the test set errors.

## Tests and Git hooks

After reproducing the analysis, run the tests separately with `pixi run --locked test`. In a Git checkout, install the pre-commit hooks and run the checks with the following commands.

    pixi run --locked python -m pre_commit install
    pixi run --locked python -m pre_commit run --all-files

The hooks check staged whitespace and run the tests on changes to Python, notebook, TOML or YAML files.

## Audit prices

The audit parses advertised prices in CHF and flags blank, unreadable, zero or negative prices. It keeps one audit row for every listing.

    pixi run --locked python -c "from zurich_airbnb.data import audit_prices, load_data; print(audit_prices(load_data()).price_status.value_counts())"

## Clean the listings

Keep listings with usable prices after checking that the audit matches the listing rows, the IDs are present and the listing IDs are unique. The cleaning log shows the listing and host counts before and after filtering.

    pixi run --locked python -c "from zurich_airbnb.data import audit_prices, load_data, prepare_listings; raw = load_data(); _, log = prepare_listings(raw, audit_prices(raw)); print(log)"

## Check neighbourhood boundaries

The boundary check uses **data/neighbourhoods.geojson**. The check lists neighbourhood names that have no matching boundary. An empty list means every recorded name matched.

    pixi run --locked python -c "from zurich_airbnb.data import load_data, unmatched_neighbourhoods; print(unmatched_neighbourhoods(load_data()))"

## Save the prepared data and test split

Run this from the repository root to regenerate the cleaned listings and test split.

    pixi run --locked prepare

The command writes **data/listings_clean.parquet** and **data/split_v1.parquet**. Join them on listing and host IDs. The split uses seed 9999 and keeps each host together while targeting 20% of listings for the test set.

## Explore the listings

With both raw data files in place, open the notebook in JupyterLab or run it from the terminal.

    pixi run --locked notebook
    pixi run --locked audit

The audit writes **eda_cleaning.executed.ipynb**. It checks the input data and shows usable-price coverage, nightly price distributions by room type, and maps of neighbourhood prices and listing counts.

## Build listing features

The feature module calculates great-circle distance to the main station in kilometres. It also counts distinct amenities and records whether Wi-Fi and a kitchen are listed. The amenity transformer keeps the listing index so the features join back to the right rows.

## Save the CV folds and score the median baseline

Run the baseline after preparing the data.

    pixi run --locked prepare
    pixi run --locked baseline

The baseline saves five host-grouped folds to **data/folds_v1.parquet** using seed 9999. For each validation fold, it predicts the median nightly price of the listings in the other four folds. The fold MAE and RMSE are saved in **results/baseline_cv.csv**.

## Compare feature sets

Run this after the baseline has saved the CV folds.

    pixi run --locked compare

The comparison keeps the Gamma GLM's settings and folds fixed. It starts with property features, then adds neighbourhood, station distance and amenities in that order. **results/feature_cv.csv** records each fold's MAE and the change from the previous feature set, in CHF per night.

## Tune the two models

The compare command also runs grid searches for the Gamma GLM and LightGBM (LGBM). Both searches use the best feature set from the fixed Gamma GLM comparison and reuse the same five CV folds. The settings with the lowest mean CV MAE are marked in **results/tuning_cv.csv**, alongside every candidate's MAE and RMSE.

## Evaluate the tuned models on the CV folds

Run validation after the grid searches.

    pixi run --locked validation

This saves out-of-fold predictions and price-band errors in **results/** and records the model with the lowest mean CV MAE in **results/final_selection.json**. It writes three plots in **figures/**: predicted versus actual prices, permutation importance across the validation folds, and partial dependence for LightGBM's five highest-ranked features.

## Evaluate the test set

Run this after validation has saved the model choice.

    pixi run --locked holdout

Both tuned models are refitted on the full training set. The baseline uses the median nightly price from that same set. The command scores all three on the test listings and writes MAE and RMSE in CHF per night to **results/holdout_metrics.csv**.

## Compare errors by listing and host

Run this after validation has saved the out-of-fold predictions.

    pixi run --locked extensions

**results/extension_bootstrap.csv** compares MAE with equal weight per listing and per host. It uses 4,000 paired host resamples for the intervals. **results/extension_errors.csv** breaks down errors by fold, room type and price band.

The holdout command also saves **results/holdout_tail.csv**, which gives the most expensive test listing's share of each model's squared error.

**results/extension_features.csv** compares bathroom and amenity features on the same folds. **results/extension_spline.csv** compares the linear guest capacity term in the Gamma GLM with a cubic spline.

## AI use statement

For this project, I drew from the methods, coding practices, examples, and problem sets covered in the D100 and D400 courses. Codex aided me in fixing error messages and debugging code. I also used Codex to assist in refining my functions in Python and for pushing commits using Git on VS Code to GitHub.

Following the project instructions and the lecturer's Q&A, to ensure my project submission is anonymous, I had Codex remove personal identifying information (name, email) from .git and pixi.toml files for anonymous marking.

No AI assisted me in deciding which analytical methods to investigate, models to create, or in interpreting results.
