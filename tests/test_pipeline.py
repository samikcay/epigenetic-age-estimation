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


def test_extended_search_oof_and_statistics(tmp_path: Path):
    from statistical_analysis import run_analysis
    from train import EXTENDED_ELASTIC_NET_ALPHAS, EXTENDED_ELASTIC_NET_L1_RATIOS

    ds = _make_synthetic_dataset(n_samples=80, n_probes=40)
    data_path = tmp_path / "synthetic.npz"
    save_dataset(data_path, ds)
    metrics_path = tmp_path / "metrics.csv"
    run_training(
        data_path,
        metrics_path,
        jobs=1,
        evaluate_test=True,
        feature_counts=(5, 10),
        n_splits=5,
        rf_trees=20,
        en_alphas=EXTENDED_ELASTIC_NET_ALPHAS,
        en_l1_ratios=EXTENDED_ELASTIC_NET_L1_RATIOS,
        extra_models=True,
    )
    metrics_df = pd.read_csv(metrics_path)
    assert set(metrics_df["model"]) == {"Mean age", "Elastic Net", "Random Forest", "SVR", "Gradient Boosting"}
    assert metrics_df["test_mae_years"].notna().sum() == 5  # baseline + best of 4 families

    oof = pd.read_csv(tmp_path / "metrics_cv_oof_predictions.csv")
    assert oof["predicted_age"].notna().all()
    assert oof.groupby("model")["sample_id"].nunique().eq(64).all()  # every dev sample predicted once
    assert set(oof["cv_fold"]) == {1, 2, 3, 4, 5}

    meta = pd.DataFrame(
        {
            "sample_id": ds.sample_ids,
            "sex": np.where(np.arange(ds.n_samples) % 2 == 0, "F", "M"),
            "ethnicity": np.where(np.arange(ds.n_samples) % 3 == 0, "Hispanic - Mexican", "Caucasian - European"),
        }
    )
    meta_path = tmp_path / "meta.csv"
    meta.to_csv(meta_path, index=False)
    results = run_analysis(
        test_predictions=tmp_path / "metrics_test_predictions.csv",
        oof_predictions=tmp_path / "metrics_cv_oof_predictions.csv",
        metadata=meta_path,
        output_dir=tmp_path / "stats",
        figures_dir=tmp_path / "figures",
        n_boot=200,
    )
    boot = results["bootstrap_test_metrics"]
    assert (boot["mae_ci_low"] <= boot["mae_years"]).all() and (boot["mae_years"] <= boot["mae_ci_high"]).all()
    assert len(results["paired_model_comparison"]) == 4
    assert set(results["subgroup_errors"]["variable"]) == {"sex", "ethnicity"}
    assert (tmp_path / "figures" / "06_bootstrap_test_mae_ci.png").exists()
    assert (tmp_path / "figures" / "07_age_acceleration_by_subgroup.png").exists()


def test_extract_metadata_from_pilot_like_header(tmp_path: Path):
    from extract_metadata import extract_metadata

    header = (
        '!Sample_geo_accession\t"GSM2"\t"GSM1"\n'
        '!Sample_characteristics_ch1\t"age (y): 67"\t"age (y): 30"\n'
        '!Sample_characteristics_ch1\t"gender: F"\t"gender: M"\n'
        '!Sample_characteristics_ch1\t"ethnicity: Caucasian - European"\t"ethnicity: Hispanic - Mexican"\n'
        "!series_matrix_table_begin\n"
    )
    source = tmp_path / "mini.txt.gz"
    with gzip.open(source, "wt", encoding="utf-8") as fh:
        fh.write(header)
    table = extract_metadata(source)
    assert table["sample_id"].tolist() == ["GSM1", "GSM2"]
    assert table["sex"].tolist() == ["M", "F"]
    assert table["age_years"].tolist() == [30.0, 67.0]


def test_demo_bundle_export_and_engine(tmp_path: Path):
    from demo_app import DemoEngine
    from export_demo_bundle import export_bundle

    ds = _make_synthetic_dataset(n_samples=80, n_probes=60)
    data_path = tmp_path / "synthetic.npz"
    save_dataset(data_path, ds)
    bundle_path = tmp_path / "demo_bundle.joblib"
    uploads_dir = tmp_path / "uploads"

    export_bundle(
        dataset_path=data_path,
        raw_matrix_gz=tmp_path / "missing_raw.gz",
        manifest_gz=tmp_path / "missing_manifest.gz",
        hannum_csv=tmp_path / "missing_hannum.csv",
        bundle_path=bundle_path,
        sample_uploads_dir=uploads_dir,
    )
    assert bundle_path.exists()
    sample_csvs = list(uploads_dir.glob("*.csv"))
    assert len(sample_csvs) == 3

    engine = DemoEngine(bundle_path)
    init = engine.get_init_payload()
    assert len(init["samples"]) == 16  # 20% hold-out of 80 samples

    first_id = init["samples"][0]["sample_id"]
    pred = engine.predict_heldout_sample(first_id)
    assert len(pred["models"]) == 5
    assert len(pred["top_contributors"]) > 0

    sim = engine.simulate_profile(base_sample_id=first_id, global_shift=0.15)
    assert sim["delta_years"] != 0.0

    uploaded = engine.predict_uploaded_csv(sample_csvs[0].read_text(encoding="utf-8"), filename=sample_csvs[0].name)
    assert uploaded["source"] == "uploaded_csv"
    assert uploaded["sample"]["matched_cpgs"] == 60
