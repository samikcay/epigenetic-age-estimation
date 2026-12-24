"""Generate publication-ready figures from EDA, CV, stability, and held-out test outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset_io import AGE_GROUP_LABELS

PALETTE = {
    "Elastic Net": "#1f77b4",
    "Random Forest": "#2ca02c",
    "SVR": "#9467bd",
    "Gradient Boosting": "#d62728",
    "Mean age": "#7f7f7f",
    "dev": "#2b6cb0",
    "test": "#dd6b20",
}
MODEL_ORDER = ("Elastic Net", "Random Forest", "SVR", "Gradient Boosting")
MODEL_MARKERS = {"Elastic Net": "o", "Random Forest": "s", "SVR": "^", "Gradient Boosting": "D"}


def _models_present(names) -> list[str]:
    present = set(names)
    return [m for m in MODEL_ORDER if m in present]


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.3)


def plot_age_distribution(sample_splits_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(sample_splits_csv)
    dev_ages = df.loc[df["split"] == "development", "age_years"].to_numpy()
    test_ages = df.loc[df["split"] == "held_out_test", "age_years"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
    bins = np.linspace(float(df["age_years"].min()), float(df["age_years"].max()), 22)
    ax.hist(dev_ages, bins=bins, alpha=0.72, color=PALETTE["dev"], label=f"Development (n={len(dev_ages)})", edgecolor="white")
    ax.hist(test_ages, bins=bins, alpha=0.80, color=PALETTE["test"], label=f"Held-out test (n={len(test_ages)})", edgecolor="white")
    ax.axvline(np.mean(dev_ages), color=PALETTE["dev"], linestyle="--", linewidth=1.3, label=f"Dev mean ({np.mean(dev_ages):.1f}y)")
    ax.axvline(np.mean(test_ages), color=PALETTE["test"], linestyle=":", linewidth=1.5, label=f"Test mean ({np.mean(test_ages):.1f}y)")

    ax.set_title("Chronological Age Distribution (GSE40279)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Number of samples")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_mae_vs_cpg_count(metrics_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(metrics_csv)
    baseline_row = df.loc[df["model"] == "Mean age"].iloc[0]

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)
    for model_name in _models_present(df["model"]):
        marker = MODEL_MARKERS[model_name]
        sub = df.loc[df["model"] == model_name]
        if sub.empty:
            continue
        best_per_k = sub.loc[sub.groupby("cpg_count")["cv_mae_years"].idxmin()].sort_values("cpg_count")
        ax.errorbar(
            best_per_k["cpg_count"],
            best_per_k["cv_mae_years"],
            yerr=best_per_k["cv_mae_sd_years"],
            marker=marker,
            linewidth=2.0,
            capsize=4,
            color=PALETTE[model_name],
            label=model_name,
        )

    ax.axhline(
        baseline_row["cv_mae_years"],
        color=PALETTE["Mean age"],
        linestyle="--",
        linewidth=1.6,
        label=f"Mean-age baseline ({baseline_row['cv_mae_years']:.2f}y)",
    )
    ax.set_xscale("log")
    counts = sorted(df.loc[df["cpg_count"] > 0, "cpg_count"].unique())
    ax.set_xticks(counts)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("Development 5-Fold CV Error vs. Number of Selected CpG Sites", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of selected CpG sites (log scale)")
    ax.set_ylabel("CV Mean Absolute Error (years, mean +/- SD)")
    ax.legend(frameon=False)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_selection_stability(stability_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(stability_csv).sort_values("cpg_count")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)
    x = np.arange(len(df))
    labels = [str(int(k)) for k in df["cpg_count"]]

    ax1.bar(x, df["mean_jaccard"], yerr=df["sd_jaccard"], capsize=4, color="#3182ce", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Pairwise Jaccard Similarity Across CV Folds", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of selected CpG sites (k)")
    ax1.set_ylabel("Jaccard similarity (mean +/- SD)")
    _style_axes(ax1)
    for xi, val, sd in zip(x, df["mean_jaccard"], df["sd_jaccard"]):
        ax1.text(xi, min(val + sd + 0.02, 1.01), f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax2.bar(x, df["core_cpgs_all_folds_pct"], color="#2f855a", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 108)
    ax2.set_title("Core CpGs Selected in All 5 Folds (%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Number of selected CpG sites (k)")
    ax2.set_ylabel("Percentage of k selected in 5/5 folds (%)")
    _style_axes(ax2)
    for xi, pct, cnt in zip(x, df["core_cpgs_all_folds_pct"], df["core_cpgs_all_folds"]):
        ax2.text(xi, min(pct + 2.0, 103), f"{pct:.0f}%\n({int(cnt)})", ha="center", va="bottom", fontsize=8)

    fig.suptitle("CpG Feature Selection Stability Across 5-Fold Cross-Validation", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_predicted_vs_actual(predictions_csv: Path, metrics_csv: Path, out_path: Path) -> None:
    preds = pd.read_csv(predictions_csv)
    metrics = pd.read_csv(metrics_csv)
    models = _models_present(preds["model"].unique())

    n_cols = min(len(models), 2)
    n_rows = int(np.ceil(len(models) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.8 * n_cols, 5.2 * n_rows), dpi=300, squeeze=False)
    for ax in axes.ravel()[len(models):]:
        ax.set_visible(False)
    for ax, model_name in zip(axes.ravel(), models):
        sub = preds.loc[preds["model"] == model_name]
        k = int(sub["cpg_count"].iloc[0])
        m_row = metrics.loc[(metrics["model"] == model_name) & metrics["test_mae_years"].notna()].iloc[0]

        y_true = sub["age_years"].to_numpy()
        y_pred = sub["predicted_age"].to_numpy()
        lo = min(float(y_true.min()), float(y_pred.min())) - 3
        hi = max(float(y_true.max()), float(y_pred.max())) + 3

        ax.scatter(y_true, y_pred, alpha=0.75, s=34, color=PALETTE[model_name], edgecolors="white", linewidth=0.4)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#333333", linewidth=1.3, label="Identity (y = x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{model_name} (k={k} CpGs)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Chronological age (years)")
        ax.set_ylabel("Predicted epigenetic age (years)")

        stats_text = (
            f"MAE  = {m_row['test_mae_years']:.2f} y\n"
            f"RMSE = {m_row['test_rmse_years']:.2f} y\n"
            f"R²   = {m_row['test_r2']:.3f}\n"
            f"n    = {len(sub)}"
        )
        ax.text(
            0.05,
            0.95,
            stats_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cbd5e0", "alpha": 0.92},
        )
        _style_axes(ax)

    fig.suptitle("Held-Out Test Set: Predicted vs. Chronological Age", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_residuals_by_age_group(predictions_csv: Path, age_residuals_csv: Path, out_path: Path) -> None:
    preds = pd.read_csv(predictions_csv)
    age_res = pd.read_csv(age_residuals_csv)
    models = _models_present(preds["model"].unique())
    if not models:
        return

    # Use best held-out model (lowest test MAE) for detailed boxplot, and compare both on MAE bar chart.
    best_model = (
        preds.loc[preds["model"].isin(models)]
        .groupby("model")["abs_error_years"]
        .mean()
        .idxmin()
    )
    best_df = preds.loc[preds["model"] == best_model]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    groups_present = [g for g in AGE_GROUP_LABELS if g in set(best_df["age_group"])]
    box_data = [best_df.loc[best_df["age_group"] == g, "residual_years"].to_numpy() for g in groups_present]

    bp = ax1.boxplot(box_data, tick_labels=groups_present, patch_artist=True, showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#90cdf4")
        patch.set_alpha(0.75)
    ax1.axhline(0.0, color="#2d3748", linestyle="--", linewidth=1.2)
    ax1.set_title(f"Held-Out Residuals by Age Group ({best_model})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Chronological age group (years)")
    ax1.set_ylabel("Residual: Predicted - Actual (years)")
    _style_axes(ax1)

    # Side-by-side MAE by age group for every evaluated model family.
    x = np.arange(len(groups_present))
    width = 0.8 / len(models)
    max_mae = 0.0
    label_fs = 7.5 if len(models) > 2 else 8.5
    for i, model_name in enumerate(models):
        sub = age_res.loc[age_res["model"] == model_name].set_index("age_group")
        maes = [float(sub.loc[g, "mae_years"]) if g in sub.index else np.nan for g in groups_present]
        finite_maes = [v for v in maes if np.isfinite(v)]
        if finite_maes:
            max_mae = max(max_mae, max(finite_maes))
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax2.bar(x + offset, maes, width=width, color=PALETTE[model_name], alpha=0.85, label=model_name)
        for bar, val in zip(bars, maes):
            if np.isfinite(val):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.12,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=label_fs,
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups_present)
    if max_mae > 0:
        ax2.set_ylim(0, max_mae * (1.32 if len(models) > 2 else 1.18))
    ax2.set_title("Held-Out MAE by Age Group", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Chronological age group (years)")
    ax2.set_ylabel("Mean Absolute Error (years)")
    ax2.legend(frameon=False, loc="upper center", ncol=2 if len(models) > 2 else 1, fontsize=8.5)
    _style_axes(ax2)

    fig.suptitle("Residual Analysis Across Age Brackets (Held-Out Test Set)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_plots(
    *,
    eda_dir: Path,
    metrics_csv: Path,
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    stem = metrics_csv.stem
    results_dir = metrics_csv.parent
    saved: list[Path] = []

    sample_splits_csv = eda_dir / "eda_sample_splits.csv"
    if sample_splits_csv.exists():
        out = figures_dir / "01_age_distribution.png"
        plot_age_distribution(sample_splits_csv, out)
        saved.append(out)

    if metrics_csv.exists():
        out = figures_dir / "02_mae_vs_cpg_count.png"
        plot_mae_vs_cpg_count(metrics_csv, out)
        saved.append(out)

    stability_csv = results_dir / f"{stem}_stability.csv"
    if stability_csv.exists():
        out = figures_dir / "03_cpg_selection_stability.png"
        plot_selection_stability(stability_csv, out)
        saved.append(out)

    predictions_csv = results_dir / f"{stem}_test_predictions.csv"
    age_residuals_csv = results_dir / f"{stem}_age_group_residuals.csv"
    if predictions_csv.exists() and metrics_csv.exists():
        out = figures_dir / "04_predicted_vs_actual_age.png"
        plot_predicted_vs_actual(predictions_csv, metrics_csv, out)
        saved.append(out)

    if predictions_csv.exists() and age_residuals_csv.exists():
        out = figures_dir / "05_residuals_by_age_group.png"
        plot_residuals_by_age_group(predictions_csv, age_residuals_csv, out)
        saved.append(out)

    for path in saved:
        print(f"Saved figure: {path}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Metrics CSV produced by train.py")
    parser.add_argument("--eda-dir", type=Path, default=Path("outputs/eda"), help="Directory containing EDA CSVs")
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Destination directory for generated PNG figures",
    )
    args = parser.parse_args()
    generate_all_plots(eda_dir=args.eda_dir, metrics_csv=args.metrics, figures_dir=args.figures_dir)


if __name__ == "__main__":
    main()
