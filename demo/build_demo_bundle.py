"""Pre-train leakage-free demo models across CpG panel sizes (k) and package held-out test profiles.

Run once to create outputs/demo/demo_bundle.joblib (~15-25 MB) and sample CSV profiles so the
browser demo starts in under 1 second and switches k instantaneously with zero retraining.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_io import load_dataset, make_dev_test_indices  # noqa: E402
from train import (  # noqa: E402
    SEED,
    compute_f_regression_scores,
    make_estimator,
    rank_top_probes,
)

PANEL_SIZES = (10, 50, 100, 500, 1000, 5000)
MODEL_FAMILIES = ("Elastic Net", "SVR", "Gradient Boosting", "Random Forest", "Mean age")

# Curated top aging biomarkers displayed as interactive gene sliders in the UI.
FEATURED_BIOMARKERS = [
    ("cg16867657", "ELOVL2", "Chr 6 • Promoter Island"),
    ("cg22454769", "FHL2", "Chr 2 • Promoter Island"),
    ("cg07553761", "TRIM59", "Chr 3 • Promoter Island"),
    ("cg10501210", "Intergenic (1q32)", "Chr 1 • OpenSea"),
    ("cg19283806", "CCDC102B", "Chr 18 • 5'UTR OpenSea"),
    ("cg16054275", "F5", "Chr 1 • Promoter OpenSea"),
]


def _pick_best_hyperparams(cv_csv: Path, family: str, k: int) -> dict:
    """Look up the CV-winning hyperparameters for (family, k) from the CV metrics table."""
    if family == "Mean age":
        return {"model": "Mean age", "cpg_count": 0, "alpha": None, "l1_ratio": None}
    if family == "Random Forest":
        return {"model": "Random Forest", "cpg_count": k, "rf_trees": 200, "jobs": -1}
    if family == "Gradient Boosting":
        return {"model": "Gradient Boosting", "cpg_count": k}

    df = pd.read_csv(cv_csv)
    sub = df.loc[(df["model"] == family) & (df["cpg_count"] == k)]
    if sub.empty:
        if family == "Elastic Net":
            return {"model": "Elastic Net", "cpg_count": k, "alpha": 0.3, "l1_ratio": 0.1}
        return {"model": "SVR", "cpg_count": k, "C": 100.0}

    best = sub.loc[sub["cv_mae_years"].idxmin()]
    if family == "Elastic Net":
        return {
            "model": "Elastic Net",
            "cpg_count": k,
            "alpha": float(best["alpha"]),
            "l1_ratio": float(best["l1_ratio"]),
        }
    if family == "SVR":
        c_val = float(best["svr_c"]) if "svr_c" in best and pd.notna(best["svr_c"]) else 100.0
        return {"model": "SVR", "cpg_count": k, "C": c_val}
    raise ValueError(f"Unsupported model family: {family}")


def build_bundle(
    dataset_path: Path = ROOT / "data/processed/gse40279_full.npz",
    metadata_path: Path = ROOT / "data/processed/gse40279_sample_metadata.csv",
    cv_metrics_path: Path = ROOT / "docs/extended_tables/gse40279_extended_cv_and_test_metrics.csv",
    out_dir: Path = ROOT / "outputs/demo",
) -> Path:
    t0 = time.perf_counter()
    print(f"Loading processed dataset from {dataset_path}...", flush=True)
    ds = load_dataset(dataset_path)
    dev_idx, test_idx = make_dev_test_indices(ds.age_years, test_size=0.20, seed=SEED, stratify=True)

    x_dev = ds.beta[dev_idx]
    y_dev = ds.age_years[dev_idx]
    x_test = ds.beta[test_idx]
    y_test = ds.age_years[test_idx]
    test_ids = ds.sample_ids[test_idx]

    max_k = max(PANEL_SIZES)
    print("Ranking CpGs strictly on the 524 development samples (zero test leakage)...", flush=True)
    f_scores = compute_f_regression_scores(x_dev, y_dev)
    top_idx = rank_top_probes(f_scores, max_k)
    top_probes = ds.probe_ids[top_idx].astype(str)

    x_dev_top = x_dev[:, top_idx].astype(np.float64, copy=True)
    x_test_top = x_test[:, top_idx].astype(np.float64, copy=True)
    col_medians = np.nanmedian(x_dev_top, axis=0)
    col_medians = np.where(np.isfinite(col_medians), col_medians, 0.5)

    # Compute Pearson r and reference percentiles on development samples for the top_k probes.
    y_centered = y_dev - y_dev.mean()
    y_norm = float(np.linalg.norm(y_centered))
    x_centered = x_dev_top - x_dev_top.mean(axis=0, keepdims=True)
    x_norm = np.linalg.norm(x_centered, axis=0)
    pearson_r = np.divide(y_centered @ x_centered, x_norm * y_norm, out=np.zeros(max_k), where=(x_norm * y_norm) > 0)

    probe_to_pos = {pid: idx for idx, pid in enumerate(top_probes.tolist())}
    biomarkers = []
    for pid, gene, region in FEATURED_BIOMARKERS:
        pos = probe_to_pos[pid]
        col = x_dev_top[:, pos]
        biomarkers.append(
            {
                "probe_id": pid,
                "pos": int(pos),
                "rank": int(pos + 1),
                "gene": gene,
                "region": region,
                "pearson_r": float(pearson_r[pos]),
                "dev_mean": float(np.mean(col)),
                "dev_p05": float(np.percentile(col, 5)),
                "dev_p95": float(np.percentile(col, 95)),
            }
        )

    # Fit models per panel size k on the 524 development samples.
    models_by_k: dict[int, dict[str, object]] = {}
    panel_metrics: dict[int, dict[str, dict[str, float]]] = {}

    for k in PANEL_SIZES:
        print(f"Fitting models for panel size k={k}...", flush=True)
        models_by_k[k] = {}
        panel_metrics[k] = {}
        for family in MODEL_FAMILIES:
            cfg = _pick_best_hyperparams(cv_metrics_path, family, k)
            est = make_estimator(cfg)
            if family == "Mean age":
                est.fit(x_dev_top[:, :1], y_dev)
                preds = est.predict(x_test_top[:, :1])
            else:
                est.fit(x_dev_top[:, :k], y_dev)
                preds = est.predict(x_test_top[:, :k])
            # Single-thread RF at inference time for low single-sample latency.
            if hasattr(est, "n_jobs"):
                est.n_jobs = 1
            models_by_k[k][family] = est
            panel_metrics[k][family] = {
                "test_mae": float(mean_absolute_error(y_test, preds)),
                "test_r2": float(r2_score(y_test, preds)),
            }

    meta_lookup: dict[str, dict[str, str]] = {}
    if metadata_path.exists():
        meta_df = pd.read_csv(metadata_path)
        for _, row in meta_df.iterrows():
            meta_lookup[str(row["sample_id"])] = {
                "sex": str(row.get("sex", "Unknown")),
                "ethnicity": str(row.get("ethnicity", "Unknown")),
                "source": str(row.get("source", "Unknown")),
            }

    test_samples = []
    for i, sid in enumerate(test_ids.tolist()):
        info = meta_lookup.get(sid, {"sex": "Unknown", "ethnicity": "Unknown", "source": "Unknown"})
        test_samples.append(
            {
                "index": i,
                "sample_id": sid,
                "age_years": float(y_test[i]),
                "sex": info["sex"],
                "ethnicity": info["ethnicity"],
                "source": info["source"],
            }
        )

    # Pick 4 clear quick-preset individuals spanning the human lifespan (young, adult, senior, centenarian).
    order_by_age = np.argsort(y_test)
    preset_targets = [
        ("Young Adult", 25.0),
        ("Middle-Aged", 52.0),
        ("Older Adult", 72.0),
        ("Extreme Age (101y)", 101.0),
    ]
    presets = []
    used: set[int] = set()
    for label, target_age in preset_targets:
        best_i = min(
            (int(idx) for idx in order_by_age if int(idx) not in used),
            key=lambda idx: abs(float(y_test[idx]) - target_age),
        )
        used.add(best_i)
        presets.append(
            {
                "label": label,
                "sample_id": str(test_ids[best_i]),
                "age_years": float(y_test[best_i]),
                "sex": test_samples[best_i]["sex"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "demo_bundle.joblib"
    bundle = {
        "panel_sizes": list(PANEL_SIZES),
        "model_families": list(MODEL_FAMILIES),
        "top_probes": top_probes,
        "col_medians": col_medians.astype(np.float32),
        "dev_mean_age": float(np.mean(y_dev)),
        "biomarkers": biomarkers,
        "models_by_k": models_by_k,
        "panel_metrics": panel_metrics,
        "test_samples": test_samples,
        "test_betas_top": x_test_top.astype(np.float32),
        "presets": presets,
    }
    joblib.dump(bundle, bundle_path, compress=3)

    # Export ready-to-upload sample CSV profiles (probe_id,beta_value) for drag-and-drop demo testing.
    csv_dir = out_dir / "sample_profiles"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for preset in presets:
        sid = preset["sample_id"]
        idx = next(s["index"] for s in test_samples if s["sample_id"] == sid)
        age_int = int(round(preset["age_years"]))
        df_profile = pd.DataFrame(
            {
                "probe_id": top_probes,
                "beta_value": np.round(x_test_top[idx], 5),
            }
        )
        csv_name = f"profile_{sid}_age{age_int}.csv"
        df_profile.to_csv(csv_dir / csv_name, index=False)

    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Saved demo bundle to {bundle_path} ({size_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s.")
    print(f"Exported {len(presets)} sample CSV profiles under {csv_dir}")
    return bundle_path


if __name__ == "__main__":
    build_bundle()
