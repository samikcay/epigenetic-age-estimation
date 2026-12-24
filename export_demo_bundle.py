"""Train and export a leakage-free model + held-out sample bundle for the live interactive demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from annotate_cpgs import load_hannum_71, load_illumina_450k_annotations
from dataset_io import assign_age_groups, load_dataset, make_dev_test_indices
from extract_metadata import extract_metadata
from train import (
    SEED,
    compute_f_regression_scores,
    impute_train_and_eval,
    make_estimator,
    rank_top_probes,
)

MAX_DEMO_PROBES = 5000


def _compute_pearson_r(x_dev_sub: np.ndarray, y_dev: np.ndarray) -> np.ndarray:
    y_c = y_dev - y_dev.mean()
    y_norm = float(np.linalg.norm(y_c))
    x_c = x_dev_sub - x_dev_sub.mean(axis=0, keepdims=True)
    x_norm = np.linalg.norm(x_c, axis=0)
    denom = x_norm * y_norm
    return np.divide(y_c @ x_c, denom, out=np.zeros(x_dev_sub.shape[1], dtype=np.float64), where=denom > 0)


def export_bundle(
    *,
    dataset_path: Path,
    raw_matrix_gz: Path,
    manifest_gz: Path,
    hannum_csv: Path,
    bundle_path: Path,
    sample_uploads_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    print(f"Loading processed dataset from {dataset_path}...", flush=True)
    dataset = load_dataset(dataset_path)
    dev_idx, test_idx = make_dev_test_indices(
        dataset.age_years, test_size=0.20, seed=SEED, stratify=True
    )

    x_dev = dataset.beta[dev_idx]
    y_dev = dataset.age_years[dev_idx]
    x_test = dataset.beta[test_idx]
    y_test = dataset.age_years[test_idx]
    test_ids = dataset.sample_ids[test_idx]

    print("Ranking top 5,000 CpGs strictly on the development set (n=524)...", flush=True)
    f_scores = compute_f_regression_scores(x_dev, y_dev)
    top_k = min(MAX_DEMO_PROBES, dataset.n_probes)
    top_idx = rank_top_probes(f_scores, top_k)
    top_probe_ids = dataset.probe_ids[top_idx].astype(str)
    top_f_scores = f_scores[top_idx]

    x_dev_top, x_test_top = impute_train_and_eval(x_dev[:, top_idx], x_test[:, top_idx])
    dev_medians = np.median(x_dev_top, axis=0).astype(np.float64)
    dev_q05 = np.percentile(x_dev_top, 5, axis=0).astype(np.float64)
    dev_q95 = np.percentile(x_dev_top, 95, axis=0).astype(np.float64)
    dev_r = _compute_pearson_r(x_dev_top, y_dev)

    # Fit winning configurations from the extended analysis strictly on the development set.
    model_specs = [
        {
            "key": "elastic_net_5000",
            "label": "Elastic Net (5,000 CpGs)",
            "short_label": "Elastic Net (Best)",
            "cpg_count": min(5000, top_k),
            "config": {"model": "Elastic Net", "cpg_count": min(5000, top_k), "alpha": 0.1, "l1_ratio": 0.05},
        },
        {
            "key": "elastic_net_50",
            "label": "Elastic Net Compact (50 CpGs)",
            "short_label": "Elastic Net (50 CpGs)",
            "cpg_count": min(50, top_k),
            "config": {"model": "Elastic Net", "cpg_count": min(50, top_k), "alpha": 0.1, "l1_ratio": 0.9},
        },
        {
            "key": "svr_500",
            "label": "SVR RBF (500 CpGs)",
            "short_label": "SVR (500 CpGs)",
            "cpg_count": min(500, top_k),
            "config": {"model": "SVR", "cpg_count": min(500, top_k), "C": 100.0},
        },
        {
            "key": "gb_500",
            "label": "Gradient Boosting (500 CpGs)",
            "short_label": "Gradient Boosting",
            "cpg_count": min(500, top_k),
            "config": {"model": "Gradient Boosting", "cpg_count": min(500, top_k)},
        },
        {
            "key": "rf_50",
            "label": "Random Forest (50 CpGs)",
            "short_label": "Random Forest",
            "cpg_count": min(50, top_k),
            "config": {"model": "Random Forest", "cpg_count": min(50, top_k), "rf_trees": 200, "jobs": -1},
        },
    ]

    fitted_models: dict[str, dict] = {}
    for spec in model_specs:
        k = spec["cpg_count"]
        est = make_estimator(spec["config"])
        est.fit(x_dev_top[:, :k], y_dev)
        preds = est.predict(x_test_top[:, :k])
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        print(
            f"  Fitted {spec['label']:32s} | Held-out MAE={mae:.3f}y | RMSE={rmse:.3f}y | R²={r2:.4f}",
            flush=True,
        )
        fitted_models[spec["key"]] = {
            "label": spec["label"],
            "short_label": spec["short_label"],
            "cpg_count": k,
            "estimator": est,
            "test_mae": mae,
            "test_rmse": rmse,
            "test_r2": r2,
        }

    # Extract exact standardized linear attribution parameters from primary Elastic Net (k=5000).
    primary_pipe = fitted_models["elastic_net_5000"]["estimator"]
    scaler = primary_pipe.named_steps["scale"]
    en_model = primary_pipe.named_steps["model"]
    en_means = scaler.mean_.astype(np.float64)
    en_scales = np.where(scaler.scale_ > 0, scaler.scale_, 1.0).astype(np.float64)
    en_coefs = en_model.coef_.astype(np.float64)
    en_intercept = float(en_model.intercept_)

    # Load demographic metadata (sex, ethnicity) from GEO series matrix if available.
    meta_lookup: dict[str, dict[str, str]] = {}
    if raw_matrix_gz.exists():
        meta_df = extract_metadata(raw_matrix_gz)
        for _, row in meta_df.iterrows():
            meta_lookup[str(row["sample_id"])] = {
                "sex": str(row.get("sex", "Unknown")),
                "ethnicity": str(row.get("ethnicity", "Unknown")),
            }

    # Load Illumina 450K gene annotations + Hannum (2013) 71-marker lookup.
    annot_map = (
        load_illumina_450k_annotations(manifest_gz, set(top_probe_ids.tolist()))
        if manifest_gz.exists()
        else {}
    )
    hannum_map = load_hannum_71(hannum_csv) if hannum_csv.exists() else {}

    probe_metadata: list[dict] = []
    for idx_pos, pid in enumerate(top_probe_ids.tolist()):
        info = annot_map.get(pid, {})
        probe_metadata.append(
            {
                "index": idx_pos,
                "probe_id": pid,
                "gene_symbol": info.get("gene_symbol", "Intergenic"),
                "genomic_region": info.get("genomic_region", "Intergenic"),
                "chr": info.get("chr", "NA"),
                "cpg_island_relation": info.get("cpg_island_relation", "OpenSea"),
                "dev_r": float(dev_r[idx_pos]),
                "dev_f": float(top_f_scores[idx_pos]),
                "en_coef": float(en_coefs[idx_pos]),
                "in_hannum_71": pid in hannum_map,
                "hannum_coef": float(hannum_map[pid]) if pid in hannum_map else None,
            }
        )

    # Select 8 diverse, high-impact biomarkers for the interactive "What-If" simulator.
    # Pick top probes with distinct genes (plus top intergenic marker) that carry non-zero Elastic Net weight.
    simulator_indices: list[int] = []
    seen_genes: set[str] = set()
    for meta in probe_metadata[:60]:
        gene = meta["gene_symbol"]
        if abs(meta["en_coef"]) < 0.02:
            continue
        if gene != "Intergenic" and gene in seen_genes:
            continue
        if gene == "Intergenic" and "Intergenic" in seen_genes:
            continue
        seen_genes.add(gene)
        simulator_indices.append(meta["index"])
        if len(simulator_indices) == 8:
            break

    # Build held-out test sample catalog (n=132) sorted by chronological age for easy live browsing.
    test_age_groups = assign_age_groups(y_test).astype(str)
    primary_test_preds = primary_pipe.predict(x_test_top)
    test_records: list[dict] = []
    for i in range(len(test_ids)):
        sid = str(test_ids[i])
        m = meta_lookup.get(sid, {"sex": "Unknown", "ethnicity": "Unknown"})
        pred_age = float(primary_test_preds[i])
        actual_age = float(y_test[i])
        test_records.append(
            {
                "row_idx": i,
                "sample_id": sid,
                "age_years": actual_age,
                "predicted_age": pred_age,
                "age_acceleration": pred_age - actual_age,
                "abs_error": abs(pred_age - actual_age),
                "age_group": str(test_age_groups[i]),
                "sex": m["sex"],
                "ethnicity": m["ethnicity"],
            }
        )

    bundle = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_summary": {
            "cohort": "NCBI GEO GSE40279 (Hannum et al., 2013)",
            "total_samples": dataset.n_samples,
            "total_cpgs": dataset.n_probes,
            "dev_samples": int(len(y_dev)),
            "test_samples": int(len(y_test)),
            "dev_mean_age": float(np.mean(y_dev)),
            "dev_median_age": float(np.median(y_dev)),
            "min_age": float(np.min(dataset.age_years)),
            "max_age": float(np.max(dataset.age_years)),
        },
        "probe_ids": top_probe_ids,
        "probe_metadata": probe_metadata,
        "simulator_indices": simulator_indices,
        "dev_medians": dev_medians,
        "dev_q05": dev_q05,
        "dev_q95": dev_q95,
        "en_means": en_means,
        "en_scales": en_scales,
        "en_coefs": en_coefs,
        "en_intercept": en_intercept,
        "models": fitted_models,
        "test_samples": test_records,
        "x_test_top": x_test_top.astype(np.float32),
    }

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=3)
    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved demo bundle to {bundle_path} ({size_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s.")

    # Also export 3 ready-to-upload single-sample CSV files (young, mid-age, elderly) for live upload demos.
    sample_uploads_dir.mkdir(parents=True, exist_ok=True)
    sorted_records = sorted(test_records, key=lambda r: r["age_years"])
    picks = [
        ("young_adult", sorted_records[2]),
        ("middle_aged", sorted_records[len(sorted_records) // 2]),
        ("centenarian", sorted_records[-1]),
    ]
    for tag, rec in picks:
        row_vec = x_test_top[rec["row_idx"]]
        df_one = pd.DataFrame([row_vec], columns=top_probe_ids)
        df_one.insert(0, "age_years", rec["age_years"])
        df_one.insert(0, "sample_id", rec["sample_id"])
        out_csv = sample_uploads_dir / f"heldout_{tag}_{rec['sample_id']}_{int(round(rec['age_years']))}y.csv"
        df_one.to_csv(out_csv, index=False, float_format="%.6f")
    print(f"Exported 3 sample CSV files for live upload testing under {sample_uploads_dir}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/gse40279_full.npz"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/GSE40279_series_matrix.txt.gz"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"),
    )
    parser.add_argument("--hannum", type=Path, default=Path("data/raw/hannum_2013_71_cpgs.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/demo_bundle/demo_bundle.joblib"))
    parser.add_argument("--uploads-dir", type=Path, default=Path("outputs/demo_bundle/sample_uploads"))
    args = parser.parse_args()
    export_bundle(
        dataset_path=args.dataset,
        raw_matrix_gz=args.raw,
        manifest_gz=args.manifest,
        hannum_csv=args.hannum,
        bundle_path=args.output,
        sample_uploads_dir=args.uploads_dir,
    )


if __name__ == "__main__":
    main()
