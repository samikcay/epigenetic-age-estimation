"""Bootstrap confidence intervals, paired model comparisons, and sex/ethnicity subgroup error analysis.

Inputs are the per-sample predictions written by train.py:
  * <stem>_test_predictions.csv     held-out test set (final models, evaluated once)
  * <stem>_cv_oof_predictions.csv   out-of-fold development predictions (each sample predicted by a
                                    CV model that never saw it)
and the per-sample covariates written by extract_metadata.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plot_results import PALETTE, _models_present, _style_axes

REFERENCE_MODEL = "Elastic Net"
SUBGROUP_COLUMNS = ("sex", "ethnicity")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum(err * err)) / ss_tot if ss_tot > 0 else float("nan")
    return mae, rmse, r2


def bootstrap_metrics(preds: pd.DataFrame, *, n_boot: int, seed: int) -> pd.DataFrame:
    """Percentile bootstrap CIs; the same resampled sample indices are reused for every model (paired)."""
    models = ["Mean age", *_models_present(preds["model"].unique())]
    sample_ids = np.sort(preds["sample_id"].unique())
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(sample_ids), size=(n_boot, len(sample_ids)))

    rows = []
    for model_name in models:
        sub = preds.loc[preds["model"] == model_name].set_index("sample_id").loc[sample_ids]
        y_true = sub["age_years"].to_numpy()
        y_pred = sub["predicted_age"].to_numpy()
        point = _metrics(y_true, y_pred)
        boots = np.array([_metrics(y_true[idx], y_pred[idx]) for idx in boot_idx])
        lo = np.percentile(boots, 2.5, axis=0)
        hi = np.percentile(boots, 97.5, axis=0)
        rows.append(
            {
                "model": model_name,
                "cpg_count": int(sub["cpg_count"].iloc[0]),
                "n_samples": len(sample_ids),
                "mae_years": point[0],
                "mae_ci_low": lo[0],
                "mae_ci_high": hi[0],
                "rmse_years": point[1],
                "rmse_ci_low": lo[1],
                "rmse_ci_high": hi[1],
                "r2": point[2],
                "r2_ci_low": lo[2],
                "r2_ci_high": hi[2],
            }
        )
    return pd.DataFrame(rows)


def paired_comparisons(preds: pd.DataFrame, *, n_boot: int, seed: int, reference: str = REFERENCE_MODEL) -> pd.DataFrame:
    """Compare every model's absolute errors with the reference model on the same samples."""
    wide = preds.pivot_table(index="sample_id", columns="model", values="abs_error_years")
    if reference not in wide:
        return pd.DataFrame()
    ref_err = wide[reference].to_numpy()
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(ref_err), size=(n_boot, len(ref_err)))

    rows = []
    for other in ["Mean age", *_models_present(wide.columns)]:
        if other == reference or other not in wide:
            continue
        diff = wide[other].to_numpy() - ref_err  # > 0 means the reference model is more accurate
        boot_means = diff[boot_idx].mean(axis=1)
        wilcoxon = stats.wilcoxon(wide[other].to_numpy(), ref_err, zero_method="wilcox")
        rows.append(
            {
                "reference_model": reference,
                "compared_model": other,
                "n_samples": len(diff),
                "mae_difference_years": float(diff.mean()),
                "diff_ci_low": float(np.percentile(boot_means, 2.5)),
                "diff_ci_high": float(np.percentile(boot_means, 97.5)),
                "pct_samples_reference_better": float(100.0 * np.mean(diff > 0)),
                "wilcoxon_p_value": float(wilcoxon.pvalue),
            }
        )
    return pd.DataFrame(rows)


def add_age_adjusted_residuals(preds: pd.DataFrame) -> pd.DataFrame:
    """Add 'age acceleration' = residual after removing its linear trend with chronological age.

    Raw residuals are biased by regression to the mean (young over-, old under-estimated), so subgroup
    comparisons use residuals with that linear age trend removed, fitted separately per model and set.
    """
    out = preds.copy()
    out["age_acceleration_years"] = np.nan
    for _, idx in out.groupby(["prediction_set", "model"]).groups.items():
        grp = out.loc[idx]
        slope, intercept = np.polyfit(grp["age_years"], grp["residual_years"], deg=1)
        out.loc[idx, "age_acceleration_years"] = grp["residual_years"] - (intercept + slope * grp["age_years"])
    return out


def subgroup_analysis(preds: pd.DataFrame, *, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (pset, model_name), grp in preds.groupby(["prediction_set", "model"], sort=False):
        if model_name == "Mean age":
            continue
        for column in SUBGROUP_COLUMNS:
            if column not in grp:
                continue
            levels = sorted(grp[column].dropna().unique())
            accel_by_level = {lvl: grp.loc[grp[column] == lvl, "age_acceleration_years"].to_numpy() for lvl in levels}
            p_value = float("nan")
            if len(levels) == 2 and all(len(v) >= 3 for v in accel_by_level.values()):
                p_value = float(stats.mannwhitneyu(*accel_by_level.values(), alternative="two-sided").pvalue)
            for lvl in levels:
                sub = grp.loc[grp[column] == lvl]
                accel = sub["age_acceleration_years"].to_numpy()
                boot = rng.choice(accel, size=(n_boot, len(accel)), replace=True).mean(axis=1)
                rows.append(
                    {
                        "prediction_set": pset,
                        "model": model_name,
                        "variable": column,
                        "level": lvl,
                        "n_samples": len(sub),
                        "mean_age_years": float(sub["age_years"].mean()),
                        "mae_years": float(sub["abs_error_years"].mean()),
                        "mean_bias_years": float(sub["residual_years"].mean()),
                        "mean_age_acceleration_years": float(accel.mean()),
                        "age_acceleration_ci_low": float(np.percentile(boot, 2.5)),
                        "age_acceleration_ci_high": float(np.percentile(boot, 97.5)),
                        "mann_whitney_p_value": p_value,
                    }
                )
    return pd.DataFrame(rows)


def plot_bootstrap_ci(boot_df: pd.DataFrame, out_path: Path) -> None:
    df = boot_df.copy()
    fig, ax = plt.subplots(figsize=(7.8, 0.75 * len(df) + 1.6), dpi=300)
    y = np.arange(len(df))[::-1]
    for yi, (_, row) in zip(y, df.iterrows()):
        color = PALETTE.get(row["model"], "#333333")
        ax.errorbar(
            row["mae_years"],
            yi,
            xerr=[[row["mae_years"] - row["mae_ci_low"]], [row["mae_ci_high"] - row["mae_years"]]],
            fmt="o",
            color=color,
            capsize=5,
            markersize=8,
            linewidth=2,
        )
        ax.text(row["mae_ci_high"] + 0.15, yi, f"{row['mae_years']:.2f} [{row['mae_ci_low']:.2f}-{row['mae_ci_high']:.2f}]",
                va="center", fontsize=8.5)
    labels = [f"{m} (k={k})" if k else m for m, k in zip(df["model"], df["cpg_count"])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Held-out test MAE (years) with 95% bootstrap CI")
    ax.set_xlim(0, float(df["mae_ci_high"].max()) * 1.35)
    ax.set_title("Held-Out Test Error with 95% Bootstrap Confidence Intervals", fontsize=11.5, fontweight="bold")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_subgroups(preds: pd.DataFrame, subgroup_df: pd.DataFrame, out_path: Path, *, model_name: str) -> None:
    data = preds.loc[(preds["prediction_set"] == "combined") & (preds["model"] == model_name)]
    columns = [c for c in SUBGROUP_COLUMNS if c in data]
    if data.empty or not columns:
        return
    fig, axes = plt.subplots(1, len(columns), figsize=(5.6 * len(columns), 4.8), dpi=300, squeeze=False)
    for ax, column in zip(axes[0], columns):
        levels = sorted(data[column].dropna().unique())
        values = [data.loc[data[column] == lvl, "age_acceleration_years"].to_numpy() for lvl in levels]
        bp = ax.boxplot(values, tick_labels=[f"{lvl}\n(n={len(v)})" for lvl, v in zip(levels, values)],
                        patch_artist=True, showmeans=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#90cdf4")
            patch.set_alpha(0.75)
        ax.axhline(0.0, color="#2d3748", linestyle="--", linewidth=1.1)
        p_rows = subgroup_df.loc[
            (subgroup_df["prediction_set"] == "combined")
            & (subgroup_df["model"] == model_name)
            & (subgroup_df["variable"] == column)
        ]
        p_value = p_rows["mann_whitney_p_value"].iloc[0] if not p_rows.empty else float("nan")
        p_text = f"Mann-Whitney p = {p_value:.3g}" if np.isfinite(p_value) else ""
        ax.set_title(f"Age acceleration by {column}\n{p_text}", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Age-adjusted residual (years)")
        _style_axes(ax)
    fig.suptitle(
        f"Epigenetic Age Acceleration by Subgroup ({model_name}, all out-of-sample predictions, n={len(data)})",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_analysis(
    *,
    test_predictions: Path,
    oof_predictions: Path,
    metadata: Path | None,
    output_dir: Path,
    figures_dir: Path,
    docs_tables_dir: Path | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    test = pd.read_csv(test_predictions)
    oof = pd.read_csv(oof_predictions)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    boot_df = bootstrap_metrics(test, n_boot=n_boot, seed=seed)
    paired_df = paired_comparisons(test, n_boot=n_boot, seed=seed)
    results = {"bootstrap_test_metrics": boot_df, "paired_model_comparison": paired_df}

    if metadata is not None and metadata.exists():
        meta = pd.read_csv(metadata).drop(columns=["age_years"], errors="ignore")
        frames = [test.assign(prediction_set="test"), oof.drop(columns=["cv_fold"]).assign(prediction_set="cv_oof")]
        # Combined = every sample's out-of-sample prediction (dev samples via CV, test samples via final model),
        # restricted to model families present in both sets.
        shared = set(test["model"]) & set(oof["model"])
        combined = pd.concat([f.loc[f["model"].isin(shared)] for f in frames], ignore_index=True)
        frames.append(combined.assign(prediction_set="combined"))
        all_preds = pd.concat(frames, ignore_index=True).merge(meta, on="sample_id", how="left")
        all_preds = add_age_adjusted_residuals(all_preds)
        subgroup_df = subgroup_analysis(all_preds, n_boot=n_boot, seed=seed)
        results["subgroup_errors"] = subgroup_df
        plot_subgroups(all_preds, subgroup_df, figures_dir / "07_age_acceleration_by_subgroup.png", model_name=REFERENCE_MODEL)
    else:
        print("No metadata CSV found; skipping sex/ethnicity subgroup analysis (run extract_metadata.py).")

    plot_bootstrap_ci(boot_df, figures_dir / "06_bootstrap_test_mae_ci.png")

    for name, df in results.items():
        df.to_csv(output_dir / f"gse40279_{name}.csv", index=False, float_format="%.4f")
        if docs_tables_dir is not None:
            docs_tables_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(docs_tables_dir / f"gse40279_{name}.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print("\nHeld-out test metrics with 95% bootstrap CIs:")
    print(boot_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if not paired_df.empty:
        print(f"\nPaired comparison against {REFERENCE_MODEL} (positive difference = {REFERENCE_MODEL} better):")
        print(paired_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if "subgroup_errors" in results:
        print("\nSubgroup age acceleration (combined out-of-sample predictions):")
        sub = results["subgroup_errors"]
        print(
            sub.loc[sub["prediction_set"] == "combined"]
            .drop(columns=["prediction_set"])
            .to_string(index=False, float_format=lambda v: f"{v:.3g}")
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-prefix", type=Path, default=Path("outputs/full_gse40279/gse40279_full_test"),
                        help="Metrics CSV path without .csv (train.py --output); prediction files are derived from it")
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/gse40279_sample_metadata.csv"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to <results dir>/statistics")
    parser.add_argument("--figures-dir", type=Path, default=None, help="Defaults to <results dir>/figures")
    parser.add_argument("--docs-tables-dir", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prefix = args.results_prefix
    results_dir = prefix.parent
    run_analysis(
        test_predictions=Path(f"{prefix}_test_predictions.csv"),
        oof_predictions=Path(f"{prefix}_cv_oof_predictions.csv"),
        metadata=args.metadata,
        output_dir=args.output_dir or results_dir / "statistics",
        figures_dir=args.figures_dir or results_dir / "figures",
        docs_tables_dir=args.docs_tables_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
