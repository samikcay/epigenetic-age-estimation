"""Exploratory data analysis for DNA methylation age estimation datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_io import assign_age_groups, load_dataset, make_dev_test_indices

CHUNK_SIZE = 50_000


def _age_stats(ages: np.ndarray) -> dict[str, float | int]:
    return {
        "n_samples": int(len(ages)),
        "min": float(np.min(ages)),
        "q25": float(np.percentile(ages, 25)),
        "median": float(np.median(ages)),
        "mean": float(np.mean(ages)),
        "std": float(np.std(ages, ddof=1)),
        "q75": float(np.percentile(ages, 75)),
        "max": float(np.max(ages)),
    }


def _compute_dev_correlations(beta_dev: np.ndarray, ages_dev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Pearson r, mean, and SD per CpG on the development set in chunks."""
    n_samples, n_probes = beta_dev.shape
    r_values = np.zeros(n_probes, dtype=np.float64)
    means = np.zeros(n_probes, dtype=np.float64)
    stds = np.zeros(n_probes, dtype=np.float64)

    y_centered = ages_dev - ages_dev.mean()
    y_norm = float(np.linalg.norm(y_centered))

    for start in range(0, n_probes, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_probes)
        chunk = beta_dev[:, start:end].astype(np.float64, copy=True)
        nan_mask = np.isnan(chunk)
        if nan_mask.any():
            col_medians = np.nanmedian(chunk, axis=0)
            col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
            rows, cols = np.where(nan_mask)
            chunk[rows, cols] = col_medians[cols]

        col_mean = chunk.mean(axis=0)
        centered = chunk - col_mean
        x_norm = np.linalg.norm(centered, axis=0)
        means[start:end] = col_mean
        stds[start:end] = np.sqrt(np.sum(centered * centered, axis=0) / max(n_samples - 1, 1))

        denom = x_norm * y_norm
        cov = y_centered @ centered
        r_values[start:end] = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)

    return r_values, means, stds


def run_eda(
    input_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    stratify: bool = True,
    top_n: int = 50,
) -> dict:
    dataset = load_dataset(input_path)
    dev_idx, test_idx = make_dev_test_indices(
        dataset.age_years, test_size=0.20, seed=seed, stratify=stratify
    )

    n_samples, n_probes = dataset.beta.shape
    missing_per_sample = np.zeros(n_samples, dtype=np.int64)
    missing_per_probe = np.zeros(n_probes, dtype=np.int64)
    zero_var_count = 0
    near_zero_var_count = 0
    beta_min = float("inf")
    beta_max = float("-inf")
    beta_sum = 0.0
    beta_valid_count = 0

    for start in range(0, n_probes, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_probes)
        chunk = dataset.beta[:, start:end]
        nan_mask = np.isnan(chunk)
        if nan_mask.any():
            missing_per_sample += nan_mask.sum(axis=1)
            missing_per_probe[start:end] = nan_mask.sum(axis=0)
            valid = chunk[~nan_mask]
        else:
            valid = chunk.ravel()

        if valid.size > 0:
            beta_min = min(beta_min, float(valid.min()))
            beta_max = max(beta_max, float(valid.max()))
            beta_sum += float(valid.sum(dtype=np.float64))
            beta_valid_count += int(valid.size)

        with np.errstate(invalid="ignore"):
            col_std = np.nanstd(chunk.astype(np.float64), axis=0)
        zero_var_count += int(np.sum((~np.isfinite(col_std)) | (col_std == 0.0)))
        near_zero_var_count += int(np.sum(np.isfinite(col_std) & (col_std < 0.01)))

    total_cells = n_samples * n_probes
    total_missing = int(missing_per_probe.sum())

    # Age group distribution for overall, development, and held-out test splits.
    all_groups = assign_age_groups(dataset.age_years)
    dev_groups = assign_age_groups(dataset.age_years[dev_idx])
    test_groups = assign_age_groups(dataset.age_years[test_idx])
    age_group_df = pd.DataFrame(
        {
            "age_group": all_groups.categories,
            "total_samples": [int((all_groups == g).sum()) for g in all_groups.categories],
            "dev_samples": [int((dev_groups == g).sum()) for g in all_groups.categories],
            "test_samples": [int((test_groups == g).sum()) for g in all_groups.categories],
        }
    )
    age_group_df["total_pct"] = (100.0 * age_group_df["total_samples"] / n_samples).round(2)

    # Top age-correlated CpGs computed strictly on the development set (no test leakage).
    r_dev, mean_dev, std_dev = _compute_dev_correlations(
        dataset.beta[dev_idx], dataset.age_years[dev_idx]
    )
    abs_r = np.abs(r_dev)
    k_top = min(top_n, n_probes)
    top_indices = np.argsort(-abs_r)[:k_top]
    top_cpgs_df = pd.DataFrame(
        {
            "rank": np.arange(1, k_top + 1),
            "probe_id": dataset.probe_ids[top_indices],
            "pearson_r_dev": r_dev[top_indices],
            "abs_pearson_r_dev": abs_r[top_indices],
            "mean_beta_dev": mean_dev[top_indices],
            "sd_beta_dev": std_dev[top_indices],
            "missing_count_all": missing_per_probe[top_indices],
        }
    )

    # Save per-sample split metadata for downstream plotting (age distribution plot).
    split_labels = np.where(np.isin(np.arange(n_samples), dev_idx), "development", "held_out_test")
    sample_meta_df = pd.DataFrame(
        {
            "sample_id": dataset.sample_ids,
            "age_years": dataset.age_years,
            "age_group": all_groups.astype(str),
            "split": split_labels,
            "missing_cpgs": missing_per_sample,
        }
    )

    summary = {
        "input_file": str(input_path),
        "n_samples": n_samples,
        "n_probes": n_probes,
        "split": {
            "seed": seed,
            "stratified": stratify,
            "dev_samples": int(len(dev_idx)),
            "test_samples": int(len(test_idx)),
        },
        "age_overall": _age_stats(dataset.age_years),
        "age_dev": _age_stats(dataset.age_years[dev_idx]),
        "age_test": _age_stats(dataset.age_years[test_idx]),
        "missing_values": {
            "total_cells": int(total_cells),
            "total_missing": total_missing,
            "missing_pct": round(100.0 * total_missing / total_cells, 6),
            "samples_with_missing": int(np.sum(missing_per_sample > 0)),
            "probes_with_missing": int(np.sum(missing_per_probe > 0)),
            "max_missing_per_sample": int(missing_per_sample.max()),
            "max_missing_per_probe": int(missing_per_probe.max()),
        },
        "methylation_summary": {
            "beta_min": beta_min,
            "beta_max": beta_max,
            "beta_mean": beta_sum / max(beta_valid_count, 1),
            "zero_variance_probes": zero_var_count,
            "near_zero_variance_probes_sd_lt_0_01": near_zero_var_count,
        },
        "dev_correlation_summary": {
            "max_abs_pearson_r": float(abs_r.max()),
            "probes_abs_r_ge_0_5": int(np.sum(abs_r >= 0.5)),
            "probes_abs_r_ge_0_6": int(np.sum(abs_r >= 0.6)),
            "probes_abs_r_ge_0_7": int(np.sum(abs_r >= 0.7)),
            "top_probe": str(dataset.probe_ids[top_indices[0]]),
            "top_probe_r": float(r_dev[top_indices[0]]),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    age_group_df.to_csv(output_dir / "eda_age_groups.csv", index=False)
    top_cpgs_df.to_csv(output_dir / "eda_top_cpgs_dev.csv", index=False, float_format="%.6f")
    sample_meta_df.to_csv(output_dir / "eda_sample_splits.csv", index=False)

    print(f"Dataset: {n_samples} samples x {n_probes:,} CpGs")
    print(
        f"Age (years): min={summary['age_overall']['min']:.1f}, "
        f"median={summary['age_overall']['median']:.1f}, "
        f"mean={summary['age_overall']['mean']:.2f} +/- {summary['age_overall']['std']:.2f}, "
        f"max={summary['age_overall']['max']:.1f}"
    )
    print(
        f"Missing values: {total_missing:,} / {total_cells:,} ({summary['missing_values']['missing_pct']:.4f}%) | "
        f"Zero-variance CpGs: {zero_var_count:,}"
    )
    print(
        f"Dev-set correlation: max |r|={summary['dev_correlation_summary']['max_abs_pearson_r']:.4f} "
        f"({summary['dev_correlation_summary']['top_probe']}), "
        f"|r|>=0.5: {summary['dev_correlation_summary']['probes_abs_r_ge_0_5']:,} CpGs"
    )
    print("\nAge group breakdown:")
    print(age_group_df.to_string(index=False))
    print(f"\nEDA artifacts saved to {output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Processed methylation dataset (.npz or .csv)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eda"),
        help="Directory for EDA summary JSON and CSV tables",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unstratified", action="store_true", help="Disable age-stratified dev/test split")
    parser.add_argument("--top-n", type=int, default=50, help="Number of top age-correlated dev CpGs to export")
    args = parser.parse_args()
    try:
        run_eda(
            args.input,
            args.output_dir,
            seed=args.seed,
            stratify=not args.unstratified,
            top_n=args.top_n,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
