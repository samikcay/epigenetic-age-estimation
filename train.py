"""Compare methylation age regressors with leakage-free CV, CpG stability, and held-out evaluation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset_io import (
    assign_age_groups,
    load_dataset,
    make_cv_splits,
    make_dev_test_indices,
)

SEED = 42
DEFAULT_FEATURE_COUNTS = (10, 25, 50, 100, 250, 500, 1000)
ELASTIC_NET_ALPHAS = (0.01, 0.1, 1.0)
ELASTIC_NET_L1_RATIOS = (0.1, 0.5, 0.9)
CHUNK_SIZE = 50_000


def compute_f_regression_scores(x_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Compute exact univariate F-regression scores in chunks, imputing NaNs with train medians."""
    n_samples, n_probes = x_train.shape
    f_scores = np.zeros(n_probes, dtype=np.float64)
    if n_samples <= 2:
        return f_scores

    y_centered = y_train.astype(np.float64) - float(np.mean(y_train))
    y_norm = float(np.linalg.norm(y_centered))
    if y_norm == 0.0:
        return f_scores

    dof = float(n_samples - 2)
    for start in range(0, n_probes, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_probes)
        chunk = x_train[:, start:end].astype(np.float64, copy=True)

        nan_mask = np.isnan(chunk)
        if nan_mask.any():
            col_medians = np.nanmedian(chunk, axis=0)
            col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
            rows, cols = np.where(nan_mask)
            chunk[rows, cols] = col_medians[cols]

        centered = chunk - chunk.mean(axis=0, keepdims=True)
        x_norm = np.linalg.norm(centered, axis=0)
        cov = y_centered @ centered
        denom = x_norm * y_norm

        r = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0.0)
        r2 = np.clip(r * r, 0.0, 1.0 - 1e-15)
        f_chunk = np.where(x_norm > 0.0, (r2 / (1.0 - r2)) * dof, 0.0)
        f_scores[start:end] = np.where(np.isfinite(f_chunk), f_chunk, 0.0)

    return f_scores


def impute_train_and_eval(
    x_train_sub: np.ndarray,
    x_eval_sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute a sliced feature subset using statistics from x_train_sub only."""
    x_tr = np.array(x_train_sub, dtype=np.float64, copy=True)
    x_ev = np.array(x_eval_sub, dtype=np.float64, copy=True)

    tr_nans = np.isnan(x_tr)
    ev_nans = np.isnan(x_ev)
    if tr_nans.any() or ev_nans.any():
        col_medians = np.nanmedian(x_tr, axis=0)
        col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
        if tr_nans.any():
            r, c = np.where(tr_nans)
            x_tr[r, c] = col_medians[c]
        if ev_nans.any():
            r, c = np.where(ev_nans)
            x_ev[r, c] = col_medians[c]
    return x_tr, x_ev


def rank_top_probes(f_scores: np.ndarray, max_k: int) -> np.ndarray:
    """Return indices of the top max_k probes by descending F-score (stable tie-breaking)."""
    if max_k >= len(f_scores):
        return np.argsort(-f_scores, kind="mergesort")
    top_unsorted = np.argpartition(-f_scores, kth=max_k - 1)[:max_k]
    # Deterministic tie-break by original probe index when scores are identical.
    order = np.lexsort((top_unsorted, -f_scores[top_unsorted]))
    return top_unsorted[order]


def build_model_configs(counts: list[int], *, rf_trees: int, jobs: int) -> list[dict]:
    """Define baseline, Elastic Net, and Random Forest model configurations."""
    configs: list[dict] = [
        {"model": "Mean age", "cpg_count": 0, "alpha": None, "l1_ratio": None},
    ]
    for k in counts:
        for alpha in ELASTIC_NET_ALPHAS:
            for l1_ratio in ELASTIC_NET_L1_RATIOS:
                configs.append(
                    {
                        "model": "Elastic Net",
                        "cpg_count": k,
                        "alpha": alpha,
                        "l1_ratio": l1_ratio,
                    }
                )
        configs.append(
            {
                "model": "Random Forest",
                "cpg_count": k,
                "alpha": None,
                "l1_ratio": None,
                "rf_trees": rf_trees,
                "jobs": jobs,
            }
        )
    return configs


def make_estimator(config: dict):
    """Instantiate a fresh scikit-learn estimator for a configuration."""
    model_name = config["model"]
    if model_name == "Mean age":
        return DummyRegressor(strategy="mean")
    if model_name == "Elastic Net":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    ElasticNet(
                        alpha=config["alpha"],
                        l1_ratio=config["l1_ratio"],
                        max_iter=50_000,
                        tol=1e-3,
                        random_state=SEED,
                    ),
                ),
            ]
        )
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=config.get("rf_trees", 200),
            max_features="sqrt",
            min_samples_leaf=3,
            random_state=SEED,
            n_jobs=config.get("jobs", 1),
        )
    raise ValueError(f"Unknown model type: {model_name}")


def compute_selection_stability(
    fold_selected_probes: dict[int, list[set[str]]],
    fold_f_scores_by_k: dict[int, dict[str, list[float]]],
    n_splits: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize pairwise Jaccard similarity across CV folds and per-CpG selection frequency."""
    stability_rows = []
    freq_rows = []

    for k in sorted(fold_selected_probes):
        fold_sets = fold_selected_probes[k]
        jaccards = [
            len(a & b) / len(a | b) if (a | b) else 1.0
            for a, b in combinations(fold_sets, 2)
        ]
        counter: Counter[str] = Counter()
        for probe_set in fold_sets:
            counter.update(probe_set)

        core_all = sum(1 for count in counter.values() if count == n_splits)
        core_majority = sum(1 for count in counter.values() if count >= (n_splits + 1) // 2)
        stability_rows.append(
            {
                "cpg_count": k,
                "mean_jaccard": float(np.mean(jaccards)),
                "sd_jaccard": float(np.std(jaccards)),
                "min_jaccard": float(np.min(jaccards)),
                "max_jaccard": float(np.max(jaccards)),
                "unique_cpgs_across_folds": len(counter),
                "core_cpgs_all_folds": core_all,
                "core_cpgs_all_folds_pct": 100.0 * core_all / k,
                "cpgs_in_majority_folds": core_majority,
            }
        )

        f_lookup = fold_f_scores_by_k[k]
        for probe_id, count in sorted(
            counter.items(),
            key=lambda item: (-item[1], -float(np.mean(f_lookup[item[0]])), item[0]),
        ):
            freq_rows.append(
                {
                    "cpg_count": k,
                    "probe_id": probe_id,
                    "folds_selected": count,
                    "fold_fraction": count / n_splits,
                    "mean_f_score": float(np.mean(f_lookup[probe_id])),
                }
            )

    return pd.DataFrame(stability_rows), pd.DataFrame(freq_rows)


def compute_age_group_residuals(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize held-out prediction error and bias by chronological age group."""
    rows = []
    for model_name, model_df in predictions_df.groupby("model", sort=False):
        for age_group, grp in model_df.groupby("age_group", observed=False, sort=False):
            if grp.empty:
                continue
            y_true = grp["age_years"].to_numpy()
            y_pred = grp["predicted_age"].to_numpy()
            residuals = y_pred - y_true
            rows.append(
                {
                    "model": model_name,
                    "age_group": str(age_group),
                    "n_samples": int(len(grp)),
                    "mean_actual_age": float(np.mean(y_true)),
                    "mae_years": float(mean_absolute_error(y_true, y_pred)),
                    "rmse_years": float(root_mean_squared_error(y_true, y_pred)),
                    "mean_bias_years": float(np.mean(residuals)),
                    "median_abs_error_years": float(np.median(np.abs(residuals))),
                }
            )
    return pd.DataFrame(rows)


def run(
    input_path: Path,
    output_path: Path,
    *,
    jobs: int,
    evaluate_test: bool,
    feature_counts: tuple[int, ...] = DEFAULT_FEATURE_COUNTS,
    n_splits: int = 5,
    rf_trees: int = 200,
    stratify: bool = True,
) -> None:
    started = time.perf_counter()
    dataset = load_dataset(input_path)
    dev_idx, test_idx = make_dev_test_indices(
        dataset.age_years, test_size=0.20, seed=SEED, stratify=stratify
    )
    x_dev = dataset.beta[dev_idx]
    y_dev = dataset.age_years[dev_idx]
    x_test = dataset.beta[test_idx]
    y_test = dataset.age_years[test_idx]
    test_sample_ids = dataset.sample_ids[test_idx]

    counts = sorted({k for k in feature_counts if 1 <= k <= dataset.n_probes}) or [dataset.n_probes]
    max_k = max(counts)
    splits = make_cv_splits(y_dev, n_splits=n_splits, seed=SEED, stratify=stratify)
    configs = build_model_configs(counts, rf_trees=rf_trees, jobs=jobs)

    fold_mae: dict[int, list[float]] = defaultdict(list)
    fold_rmse: dict[int, list[float]] = defaultdict(list)
    fold_r2: dict[int, list[float]] = defaultdict(list)
    fold_selected_probes: dict[int, list[set[str]]] = {k: [] for k in counts}
    fold_f_scores_by_k: dict[int, dict[str, list[float]]] = {k: defaultdict(list) for k in counts}

    print(
        f"Loaded {dataset.n_samples} samples x {dataset.n_probes:,} CpGs "
        f"(dev={len(y_dev)}, held-out test={len(y_test)})."
    )
    print(f"Testing CpG counts: {counts} across {n_splits} CV folds...", flush=True)

    for fold_num, (tr_idx, va_idx) in enumerate(splits, start=1):
        fold_t0 = time.perf_counter()
        x_tr_fold = x_dev[tr_idx]
        y_tr_fold = y_dev[tr_idx]
        x_va_fold = x_dev[va_idx]
        y_va_fold = y_dev[va_idx]

        # Fit feature ranking strictly inside the training fold (no leakage).
        f_scores = compute_f_regression_scores(x_tr_fold, y_tr_fold)
        top_max_idx = rank_top_probes(f_scores, max_k)
        x_tr_top, x_va_top = impute_train_and_eval(x_tr_fold[:, top_max_idx], x_va_fold[:, top_max_idx])

        for k in counts:
            k_indices = top_max_idx[:k]
            selected_ids = set(dataset.probe_ids[k_indices].tolist())
            fold_selected_probes[k].append(selected_ids)
            for idx in k_indices:
                fold_f_scores_by_k[k][str(dataset.probe_ids[idx])].append(float(f_scores[idx]))

        for cfg_idx, cfg in enumerate(configs):
            estimator = make_estimator(cfg)
            k = cfg["cpg_count"]
            if k == 0:
                estimator.fit(x_tr_top[:, :1], y_tr_fold)
                preds = estimator.predict(x_va_top[:, :1])
            else:
                estimator.fit(x_tr_top[:, :k], y_tr_fold)
                preds = estimator.predict(x_va_top[:, :k])

            fold_mae[cfg_idx].append(float(mean_absolute_error(y_va_fold, preds)))
            fold_rmse[cfg_idx].append(float(root_mean_squared_error(y_va_fold, preds)))
            fold_r2[cfg_idx].append(float(r2_score(y_va_fold, preds)))

        print(f"  Fold {fold_num}/{n_splits} completed in {time.perf_counter() - fold_t0:.1f}s.", flush=True)

    records = []
    for cfg_idx, cfg in enumerate(configs):
        records.append(
            {
                "model": cfg["model"],
                "cpg_count": cfg["cpg_count"],
                "alpha": cfg["alpha"],
                "l1_ratio": cfg["l1_ratio"],
                "cv_mae_years": float(np.mean(fold_mae[cfg_idx])),
                "cv_mae_sd_years": float(np.std(fold_mae[cfg_idx])),
                "cv_rmse_years": float(np.mean(fold_rmse[cfg_idx])),
                "cv_rmse_sd_years": float(np.std(fold_rmse[cfg_idx])),
                "cv_r2": float(np.mean(fold_r2[cfg_idx])),
                "cv_r2_sd": float(np.std(fold_r2[cfg_idx])),
                "selected_model": False,
            }
        )

    # Pick overall winning non-baseline configuration by lowest development CV MAE.
    non_baseline = [(i, rec) for i, rec in enumerate(records) if rec["model"] != "Mean age"]
    winner_idx, _ = min(non_baseline, key=lambda item: item[1]["cv_mae_years"])
    records[winner_idx]["selected_model"] = True

    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_path.stem

    # Always export CpG selection stability from CV folds.
    stability_df, freq_df = compute_selection_stability(
        fold_selected_probes, fold_f_scores_by_k, n_splits=n_splits
    )
    stability_path = output_dir / f"{stem}_stability.csv"
    freq_path = output_dir / f"{stem}_cpg_frequency.csv"
    stability_df.to_csv(stability_path, index=False, float_format="%.6f")
    freq_df.to_csv(freq_path, index=False, float_format="%.6f")

    if evaluate_test:
        # Score the baseline and the best configuration of each model family once on the untouched holdout.
        best_per_family: list[int] = [0]
        for family in ("Elastic Net", "Random Forest"):
            family_candidates = [
                (i, rec) for i, rec in enumerate(records) if rec["model"] == family
            ]
            if family_candidates:
                best_idx, _ = min(family_candidates, key=lambda item: item[1]["cv_mae_years"])
                best_per_family.append(best_idx)

        dev_f_scores = compute_f_regression_scores(x_dev, y_dev)
        dev_top_idx = rank_top_probes(dev_f_scores, max_k)
        x_dev_top, x_test_top = impute_train_and_eval(x_dev[:, dev_top_idx], x_test[:, dev_top_idx])

        pred_frames = []
        selected_cpg_rows = []
        test_age_groups = assign_age_groups(y_test)

        for cfg_idx in best_per_family:
            cfg = configs[cfg_idx]
            rec = records[cfg_idx]
            estimator = make_estimator(cfg)
            k = cfg["cpg_count"]
            if k == 0:
                estimator.fit(x_dev_top[:, :1], y_dev)
                preds = estimator.predict(x_test_top[:, :1])
            else:
                estimator.fit(x_dev_top[:, :k], y_dev)
                preds = estimator.predict(x_test_top[:, :k])

            rec["test_mae_years"] = float(mean_absolute_error(y_test, preds))
            rec["test_rmse_years"] = float(root_mean_squared_error(y_test, preds))
            rec["test_r2"] = float(r2_score(y_test, preds))

            pred_frames.append(
                pd.DataFrame(
                    {
                        "model": cfg["model"],
                        "cpg_count": k,
                        "sample_id": test_sample_ids,
                        "age_years": y_test,
                        "predicted_age": preds,
                        "residual_years": preds - y_test,
                        "abs_error_years": np.abs(preds - y_test),
                        "age_group": test_age_groups.astype(str),
                    }
                )
            )

            # Export final selected CpGs and model importance/coefficients for non-baseline models.
            if k > 0:
                chosen_indices = dev_top_idx[:k]
                chosen_probes = dataset.probe_ids[chosen_indices]
                chosen_f = dev_f_scores[chosen_indices]
                if cfg["model"] == "Elastic Net":
                    weights = estimator.named_steps["model"].coef_
                    for rank, (pid, fval, weight) in enumerate(
                        zip(chosen_probes, chosen_f, weights, strict=True), start=1
                    ):
                        selected_cpg_rows.append(
                            {
                                "model": cfg["model"],
                                "cpg_count": k,
                                "rank_by_f": rank,
                                "probe_id": str(pid),
                                "dev_f_score": float(fval),
                                "model_weight_or_importance": float(weight),
                                "is_nonzero": bool(abs(weight) > 1e-12),
                            }
                        )
                elif cfg["model"] == "Random Forest":
                    importances = estimator.feature_importances_
                    for rank, (pid, fval, imp) in enumerate(
                        zip(chosen_probes, chosen_f, importances, strict=True), start=1
                    ):
                        selected_cpg_rows.append(
                            {
                                "model": cfg["model"],
                                "cpg_count": k,
                                "rank_by_f": rank,
                                "probe_id": str(pid),
                                "dev_f_score": float(fval),
                                "model_weight_or_importance": float(imp),
                                "is_nonzero": bool(imp > 0.0),
                            }
                        )

        predictions_df = pd.concat(pred_frames, ignore_index=True)
        age_residuals_df = compute_age_group_residuals(predictions_df)
        selected_cpgs_df = pd.DataFrame(selected_cpg_rows)

        predictions_path = output_dir / f"{stem}_test_predictions.csv"
        age_res_path = output_dir / f"{stem}_age_group_residuals.csv"
        selected_cpgs_path = output_dir / f"{stem}_final_cpgs.csv"

        predictions_df.to_csv(predictions_path, index=False, float_format="%.6f")
        age_residuals_df.to_csv(age_res_path, index=False, float_format="%.6f")
        selected_cpgs_df.to_csv(selected_cpgs_path, index=False, float_format="%.6f")
        print(f"Held-out predictions saved to {predictions_path}")
        print(f"Age-group residuals saved to {age_res_path}")
        print(f"Final selected CpGs saved to {selected_cpgs_path}")

    metrics = pd.DataFrame(records)
    metrics.to_csv(output_path, index=False, float_format="%.6f")

    best_by_model = metrics.loc[metrics.groupby("model")["cv_mae_years"].idxmin()]
    elapsed = time.perf_counter() - started
    print(f"\nCompleted in {elapsed:.1f}s | Samples: {dataset.n_samples} | Candidate CpGs: {dataset.n_probes:,}")
    print("\nBest configuration per model (by development CV MAE):")
    display_cols = [
        col
        for col in [
            "model",
            "cpg_count",
            "alpha",
            "l1_ratio",
            "cv_mae_years",
            "cv_mae_sd_years",
            "cv_r2",
            "test_mae_years",
            "test_rmse_years",
            "test_r2",
            "selected_model",
        ]
        if col in best_by_model.columns
    ]
    print(best_by_model[display_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nCpG selection stability across CV folds:")
    print(
        stability_df[["cpg_count", "mean_jaccard", "min_jaccard", "core_cpgs_all_folds", "core_cpgs_all_folds_pct"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3f}")
    )
    print(f"\nMetrics saved to {output_path}")
    print(f"Stability saved to {stability_path}")


def _parse_feature_counts(raw: str) -> tuple[int, ...]:
    counts = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not counts or any(k < 1 for k in counts):
        raise argparse.ArgumentTypeError("Feature counts must be positive comma-separated integers.")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Processed methylation dataset (.npz or .csv)")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV for CV/test metrics")
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel threads for Random Forest (default: -1)")
    parser.add_argument(
        "--feature-counts",
        type=_parse_feature_counts,
        default=DEFAULT_FEATURE_COUNTS,
        help="Comma-separated CpG subset sizes to test (default: 10,25,50,100,250,500,1000)",
    )
    parser.add_argument("--splits", type=int, default=5, help="Number of CV folds (default: 5)")
    parser.add_argument("--rf-trees", type=int, default=200, help="Number of trees for Random Forest (default: 200)")
    parser.add_argument("--unstratified", action="store_true", help="Disable age-stratified splits/CV")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Score the selected models and baseline once on the untouched 20%% holdout set",
    )
    args = parser.parse_args()
    try:
        run(
            args.input,
            args.output,
            jobs=args.jobs,
            evaluate_test=args.evaluate_test,
            feature_counts=args.feature_counts,
            n_splits=args.splits,
            rf_trees=args.rf_trees,
            stratify=not args.unstratified,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
