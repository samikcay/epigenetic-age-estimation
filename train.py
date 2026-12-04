"""Compare methylation age regressors on a sample-by-CpG CSV."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURE_COUNTS = (10, 25, 50, 100, 500)


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Validate identities, numeric age labels, and CpG-only model inputs."""
    columns = pd.read_csv(path, nrows=0).columns
    if not {"sample_id", "age_years"}.issubset(columns):
        raise ValueError("Expected sample_id and age_years columns.")
    features = columns.drop(["sample_id", "age_years"])
    if features.empty or any(not re.fullmatch(r"cg\d{8}", name) for name in features):
        raise ValueError("Expected only CpG columns (such as cg00000001) after the identifiers and age.")

    types = {name: "float32" for name in features}
    types.update(sample_id="string", age_years="float64")
    table = pd.read_csv(path, dtype=types)
    if table["sample_id"].isna().any() or not table["sample_id"].is_unique:
        raise ValueError("Sample IDs must be present and unique.")
    table = table.set_index("sample_id").sort_index()
    ages = table.pop("age_years")
    if len(ages) < 15 or not np.isfinite(ages).all() or (ages < 0).any() or ages.nunique() < 2:
        raise ValueError("Expected at least 15 samples with valid ages and more than one distinct age.")
    if np.any((table < 0) | (table > 1)):
        raise ValueError("CpG values must be between 0 and 1 or missing.")
    return table, ages


def make_pipeline(estimator: RegressorMixin, *, scale: bool = False) -> Pipeline:
    """Keep fitted data transformations inside each cross-validation fold."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("select", SelectKBest(score_func=f_regression)),
        ("scale", StandardScaler() if scale else "passthrough"),
        ("model", estimator),
    ])


def run(input_path: Path, output_path: Path, *, jobs: int, evaluate_test: bool) -> None:
    features, ages = load_data(input_path)
    x_dev, x_test, y_dev, y_test = train_test_split(
        features, ages, test_size=0.20, random_state=SEED
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    counts = [k for k in FEATURE_COUNTS if k <= features.shape[1]] or [features.shape[1]]
    experiments = {
        "Mean age": (DummyRegressor(strategy="mean"), {}),
        "Elastic Net": (
            make_pipeline(ElasticNet(max_iter=10_000), scale=True),
            {"select__k": counts, "model__alpha": [0.01, 0.1, 1.0]},
        ),
        "Random Forest": (
            make_pipeline(RandomForestRegressor(
                n_estimators=100, max_features="sqrt", min_samples_leaf=3, random_state=SEED
            )),
            {"select__k": counts},
        ),
    }
    records = []
    candidates = []
    for name, (estimator, parameters) in experiments.items():
        search = GridSearchCV(
            estimator, parameters, scoring="neg_mean_absolute_error", cv=folds,
            refit=False, n_jobs=jobs, error_score="raise",
        ).fit(x_dev, y_dev)
        results = search.cv_results_
        for i, params in enumerate(results["params"]):
            record = {
                "model": name,
                "cpg_count": params.get("select__k", 0),
                "alpha": params.get("model__alpha"),
                "cv_mae_years": -results["mean_test_score"][i],
                "cv_mae_sd_years": results["std_test_score"][i],
                "selected_model": False,
            }
            records.append(record)
            candidates.append((record, estimator, params))

    winner = min(candidates[1:], key=lambda row: row[0]["cv_mae_years"])
    winner[0]["selected_model"] = True
    if evaluate_test:
        # Score the selected configuration and the baseline once on the held-out set.
        for record, estimator, params in (candidates[0], winner):
            predicted = clone(estimator).set_params(**params).fit(x_dev, y_dev).predict(x_test)
            record.update(
                test_mae_years=mean_absolute_error(y_test, predicted),
                test_rmse_years=root_mean_squared_error(y_test, predicted),
                test_r2=r2_score(y_test, predicted),
            )

    metrics = pd.DataFrame(records)
    best_by_model = metrics.loc[metrics.groupby("model")["cv_mae_years"].idxmin()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_path, index=False, float_format="%.6f")
    print(f"Samples: {len(ages)} | Development: {len(y_dev)} | Held out: {len(y_test)}")
    print(f"Candidate CpGs: {features.shape[1]}")
    print(best_by_model.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Metrics saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--evaluate-test", action="store_true", help="Score the chosen model on the holdout")
    args = parser.parse_args()
    try:
        run(args.input, args.output, jobs=args.jobs, evaluate_test=args.evaluate_test)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
