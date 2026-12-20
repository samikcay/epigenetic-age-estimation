"""Automated tests for data loading, F-score parity, leakage-free training, EDA, and plotting."""

from __future__ import annotations

from pathlib import Path
import gzip

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import f_regression

from annotate_cpgs import load_illumina_450k_annotations
from dataset_io import load_dataset, save_dataset, validate_dataset
from eda import run_eda
from plot_results import generate_all_plots
from prepare_gse40279 import prepare
from train import compute_f_regression_scores, impute_train_and_eval, run as run_training


def _make_synthetic_dataset(n_samples: int = 80, n_probes: int = 60, seed: int = 7):
    rng = np.random.default_rng(seed)
    ages = np.linspace(20.0, 90.0, n_samples) + rng.normal(0.0, 1.0, size=n_samples)
    ages = np.clip(ages, 18.0, 100.0)
    beta = rng.uniform(0.1, 0.9, size=(n_samples, n_probes)).astype(np.float32)
    # Inject strong age signal into the first 8 CpGs.
    age_norm = (ages - ages.min()) / (ages.max() - ages.min())
    for j in range(8):
        sign = 1.0 if j % 2 == 0 else -1.0
        signal = 0.5 + sign * 0.35 * (age_norm - 0.5) + rng.normal(0.0, 0.03, size=n_samples)
        beta[:, j] = np.clip(signal, 0.0, 1.0).astype(np.float32)
    # Add a few missing values and one constant CpG column.
    beta[0, 0] = np.nan
    beta[5, 3] = np.nan
    beta[:, -1] = 0.5

    sample_ids = np.array([f"GSM{1000 + i}" for i in range(n_samples)], dtype=str)
    probe_ids = np.array([f"cg{j + 1:08d}" for j in range(n_probes)], dtype=str)
    return validate_dataset(sample_ids, ages, probe_ids, beta)


def test_npz_and_csv_round_trip(tmp_path: Path):
    ds = _make_synthetic_dataset(n_samples=30, n_probes=20)
    npz_path = tmp_path / "sample.npz"
    csv_path = tmp_path / "sample.csv"

    save_dataset(npz_path, ds)
    save_dataset(csv_path, ds)

    loaded_npz = load_dataset(npz_path)
    loaded_csv = load_dataset(csv_path)

    np.testing.assert_array_equal(loaded_npz.sample_ids, ds.sample_ids)
    np.testing.assert_array_equal(loaded_npz.probe_ids, ds.probe_ids)
    np.testing.assert_allclose(loaded_npz.age_years, ds.age_years)
    np.testing.assert_allclose(loaded_npz.beta, ds.beta, equal_nan=True)

    np.testing.assert_array_equal(loaded_csv.sample_ids, ds.sample_ids)
    np.testing.assert_allclose(loaded_csv.beta, ds.beta, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_f_regression_matches_sklearn():
    ds = _make_synthetic_dataset(n_samples=60, n_probes=40)
    x_imp, _ = impute_train_and_eval(ds.beta, ds.beta[:5])
    custom_f = compute_f_regression_scores(ds.beta, ds.age_years)
    sklearn_f, _ = f_regression(x_imp, ds.age_years, center=True)
    sklearn_f = np.nan_to_num(sklearn_f, nan=0.0)
    np.testing.assert_allclose(custom_f, sklearn_f, rtol=1e-5, atol=1e-5)


def test_prepare_pilot_gzip_to_npz(tmp_path: Path):
    pilot_gz = Path("data/raw/GSE40279_series_matrix.first256k.gz")
    if not pilot_gz.exists():
        pytest.skip("Pilot gzip not available locally.")
    out_npz = tmp_path / "pilot_20.npz"
    prepare(pilot_gz, out_npz, probe_limit=20)
    ds = load_dataset(out_npz)
    assert ds.n_samples == 656
    assert ds.n_probes == 20


def test_end_to_end_eda_train_and_plot(tmp_path: Path):
    ds = _make_synthetic_dataset(n_samples=80, n_probes=40)
    data_path = tmp_path / "synthetic.npz"
    save_dataset(data_path, ds)

    eda_dir = tmp_path / "eda"
    summary = run_eda(data_path, eda_dir, top_n=10)
    assert summary["n_samples"] == 80
    assert summary["n_probes"] == 40
    assert (eda_dir / "eda_summary.json").exists()
    assert (eda_dir / "eda_top_cpgs_dev.csv").exists()

    metrics_path = tmp_path / "metrics.csv"
    run_training(
        data_path,
        metrics_path,
        jobs=1,
        evaluate_test=True,
        feature_counts=(5, 10, 20),
        n_splits=5,
        rf_trees=30,
    )
    metrics_df = pd.read_csv(metrics_path)
    assert (metrics_df["selected_model"] == True).sum() == 1
    assert metrics_df["test_mae_years"].notna().sum() == 3  # Mean age + best EN + best RF

    # Best model should substantially outperform mean-age baseline on synthetic age signal.
    en_mae = metrics_df.loc[metrics_df["model"] == "Elastic Net", "test_mae_years"].dropna().min()
    base_mae = metrics_df.loc[metrics_df["model"] == "Mean age", "test_mae_years"].dropna().min()
    assert en_mae < base_mae * 0.5

    figures_dir = tmp_path / "figures"
    saved = generate_all_plots(eda_dir=eda_dir, metrics_csv=metrics_path, figures_dir=figures_dir)
    assert len(saved) == 5
    for fig_path in saved:
        assert fig_path.exists() and fig_path.stat().st_size > 1000


def test_illumina_manifest_annotation_parser(tmp_path: Path):
    manifest_gz = tmp_path / "mini_450k.csv.gz"
    content = (
        "Illumina, Inc.\n"
        "[Assay]\n"
        "IlmnID,CHR,MAPINFO,UCSC_RefGene_Name,UCSC_RefGene_Group,Relation_to_UCSC_CpG_Island\n"
        "cg16867657,6,11044877,ELOVL2;ELOVL2,TSS1500;TSS1500,Island\n"
        "cg10501210,1,207997020,,,\n"
        "[Controls]\n"
        "ctrl,1,1,X,Y,Z\n"
    )
    with gzip.open(manifest_gz, "wt", encoding="utf-8") as fh:
        fh.write(content)

    parsed = load_illumina_450k_annotations(manifest_gz, {"cg16867657", "cg10501210"})
    assert parsed["cg16867657"]["gene_symbol"] == "ELOVL2"
    assert parsed["cg16867657"]["genomic_region"] == "TSS1500"
    assert parsed["cg16867657"]["cpg_island_relation"] == "Island"
    assert parsed["cg10501210"]["gene_symbol"] == "Intergenic"
    assert parsed["cg10501210"]["cpg_island_relation"] == "OpenSea"
