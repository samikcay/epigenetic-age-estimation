"""Run the complete reproducible GSE40279 methylation age estimation pipeline end-to-end."""

from __future__ import annotations

import argparse
from pathlib import Path

from eda import run_eda
from plot_results import generate_all_plots
from prepare_gse40279 import prepare
from train import (
    DEFAULT_FEATURE_COUNTS,
    ELASTIC_NET_ALPHAS,
    ELASTIC_NET_L1_RATIOS,
    EXTENDED_ELASTIC_NET_ALPHAS,
    EXTENDED_ELASTIC_NET_L1_RATIOS,
    EXTENDED_FEATURE_COUNTS,
    run as run_training,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw/GSE40279_series_matrix.txt.gz"),
        help="Path to downloaded GSE40279_series_matrix.txt.gz",
    )
    parser.add_argument(
        "--processed",
        type=Path,
        default=Path("data/processed/gse40279_full.npz"),
        help="Path to processed .npz (or .csv) dataset",
    )
    parser.add_argument(
        "--probes",
        type=int,
        default=0,
        help="Number of probes to extract (0 = all probes in full matrix)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/full_gse40279"),
        help="Directory for metrics, stability tables, EDA, and figures",
    )
    parser.add_argument(
        "--force-prepare",
        action="store_true",
        help="Rebuild the processed dataset even if it already exists",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Run final held-out test set evaluation after CV model selection",
    )
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel threads for Random Forest")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Extended search (CpG counts up to 5000, wider Elastic Net grid, SVR + Gradient Boosting)",
    )
    args = parser.parse_args()

    if args.force_prepare or not args.processed.exists():
        print("=== Step 1/4: Preparing processed methylation matrix ===", flush=True)
        probe_limit = None if args.probes == 0 else args.probes
        prepare(args.raw, args.processed, probe_limit)
    else:
        print(f"=== Step 1/4: Using existing processed dataset at {args.processed} ===", flush=True)

    eda_dir = args.output_dir / "eda"
    print("\n=== Step 2/4: Exploratory Data Analysis ===", flush=True)
    run_eda(args.processed, eda_dir)

    metrics_path = args.output_dir / ("gse40279_full_test.csv" if args.evaluate_test else "gse40279_full_cv.csv")
    print("\n=== Step 3/4: Cross-Validation, Stability & Model Training ===", flush=True)
    run_training(
        args.processed,
        metrics_path,
        jobs=args.jobs,
        evaluate_test=args.evaluate_test,
        feature_counts=EXTENDED_FEATURE_COUNTS if args.extended else DEFAULT_FEATURE_COUNTS,
        en_alphas=EXTENDED_ELASTIC_NET_ALPHAS if args.extended else ELASTIC_NET_ALPHAS,
        en_l1_ratios=EXTENDED_ELASTIC_NET_L1_RATIOS if args.extended else ELASTIC_NET_L1_RATIOS,
        extra_models=args.extended,
    )

    figures_dir = args.output_dir / "figures"
    print("\n=== Step 4/4: Generating Evaluation Figures ===", flush=True)
    generate_all_plots(eda_dir=eda_dir, metrics_csv=metrics_path, figures_dir=figures_dir)
    print(f"\nPipeline complete! All outputs saved under {args.output_dir}")


if __name__ == "__main__":
    main()
