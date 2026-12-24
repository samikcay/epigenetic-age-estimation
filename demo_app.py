"""Local interactive web demo for GSE40279 epigenetic age estimation (zero extra dependencies)."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

import joblib
import numpy as np
import pandas as pd

DEFAULT_BUNDLE = Path("outputs/demo_bundle/demo_bundle.joblib")
UI_DIR = Path(__file__).resolve().parent / "demo_ui"
DOCS_FIGURES_DIR = Path(__file__).resolve().parent / "docs" / "extended_figures"
DOCS_TABLES_DIR = Path(__file__).resolve().parent / "docs" / "extended_tables"


class DemoEngine:
    """In-memory inference and biomarker attribution engine backed by the exported bundle."""

    def __init__(self, bundle_path: Path) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Demo bundle not found at {bundle_path}. "
                "Run `python export_demo_bundle.py` first to train and export the bundle."
            )
        self.bundle: dict[str, Any] = joblib.load(bundle_path)
        self.probe_ids: np.ndarray = self.bundle["probe_ids"]
        self.probe_to_idx: dict[str, int] = {
            str(pid): i for i, pid in enumerate(self.probe_ids.tolist())
        }
        self.probe_meta: list[dict[str, Any]] = self.bundle["probe_metadata"]
        self.dev_medians: np.ndarray = self.bundle["dev_medians"]
        self.dev_q05: np.ndarray = self.bundle["dev_q05"]
        self.dev_q95: np.ndarray = self.bundle["dev_q95"]
        self.en_means: np.ndarray = self.bundle["en_means"]
        self.en_scales: np.ndarray = self.bundle["en_scales"]
        self.en_coefs: np.ndarray = self.bundle["en_coefs"]
        self.en_intercept: float = float(self.bundle["en_intercept"])
        self.models: dict[str, dict[str, Any]] = self.bundle["models"]
        self.x_test_top: np.ndarray = self.bundle["x_test_top"]
        self.test_samples: list[dict[str, Any]] = self.bundle["test_samples"]
        self.sample_by_id: dict[str, dict[str, Any]] = {
            rec["sample_id"]: rec for rec in self.test_samples
        }
        self.simulator_indices: list[int] = list(self.bundle["simulator_indices"])
        self._dev_r_vec = np.array([m["dev_r"] for m in self.probe_meta], dtype=np.float64)
        self._benchmark_tables = self._load_benchmark_tables()

    def _load_benchmark_tables(self) -> dict[str, list[dict[str, Any]]]:
        tables: dict[str, list[dict[str, Any]]] = {}
        mapping = {
            "bootstrap": DOCS_TABLES_DIR / "gse40279_bootstrap_test_metrics.csv",
            "paired": DOCS_TABLES_DIR / "gse40279_paired_model_comparison.csv",
            "age_residuals": DOCS_TABLES_DIR / "gse40279_extended_age_group_residuals.csv",
            "stability": DOCS_TABLES_DIR / "gse40279_extended_cpg_stability.csv",
        }
        for key, path in mapping.items():
            if path.exists():
                df = pd.read_csv(path)
                tables[key] = json.loads(df.to_json(orient="records"))
            else:
                tables[key] = []
        return tables

    def _predict_vector(self, vec: np.ndarray) -> dict[str, Any]:
        """Run all fitted models and exact Elastic Net per-CpG attributions on a 5,000-CpG vector."""
        x_row = np.asarray(vec, dtype=np.float64).reshape(1, -1)
        model_preds = []
        for key, info in self.models.items():
            k = int(info["cpg_count"])
            pred = float(info["estimator"].predict(x_row[:, :k])[0])
            model_preds.append(
                {
                    "key": key,
                    "label": info["label"],
                    "short_label": info["short_label"],
                    "cpg_count": k,
                    "predicted_age": round(pred, 2),
                    "test_mae": round(float(info["test_mae"]), 2),
                    "test_r2": round(float(info["test_r2"]), 3),
                }
            )

        # Exact linear decomposition for Elastic Net (k=5000): y_hat = intercept + sum(contrib_j)
        z = (x_row[0] - self.en_means) / self.en_scales
        contribs = self.en_coefs * z
        top_order = np.argsort(-np.abs(contribs))[:12]
        top_contributors = []
        for idx in top_order.tolist():
            meta = self.probe_meta[idx]
            top_contributors.append(
                {
                    "probe_id": meta["probe_id"],
                    "gene_symbol": meta["gene_symbol"],
                    "genomic_region": meta["genomic_region"],
                    "chr": meta["chr"],
                    "cpg_island_relation": meta["cpg_island_relation"],
                    "in_hannum_71": bool(meta["in_hannum_71"]),
                    "beta_value": round(float(x_row[0, idx]), 4),
                    "cohort_median": round(float(self.dev_medians[idx]), 4),
                    "dev_r": round(float(meta["dev_r"]), 3),
                    "contribution_years": round(float(contribs[idx]), 3),
                }
            )

        primary_pred = float(self.en_intercept + float(np.sum(contribs)))
        sim_values = {
            self.probe_meta[idx]["probe_id"]: round(float(x_row[0, idx]), 4)
            for idx in self.simulator_indices
        }
        return {
            "primary_predicted_age": round(primary_pred, 2),
            "baseline_intercept": round(self.en_intercept, 2),
            "models": model_preds,
            "top_contributors": top_contributors,
            "simulator_values": sim_values,
        }

    def get_init_payload(self) -> dict[str, Any]:
        sorted_samples = sorted(self.test_samples, key=lambda r: (r["age_years"], r["sample_id"]))
        # Pick 4 informative spotlight samples across the full lifespan.
        young = sorted_samples[2]
        mid = sorted_samples[len(sorted_samples) // 2]
        elder = sorted_samples[-1]
        best_fit = min(sorted_samples, key=lambda r: r["abs_error"])
        spotlights = [
            {"tag": "Young adult", "sample_id": young["sample_id"], "age_years": young["age_years"]},
            {"tag": "Median cohort age", "sample_id": mid["sample_id"], "age_years": mid["age_years"]},
            {"tag": "Exact clock hit", "sample_id": best_fit["sample_id"], "age_years": best_fit["age_years"]},
            {"tag": "Centenarian (101 y)", "sample_id": elder["sample_id"], "age_years": elder["age_years"]},
        ]

        sim_markers = []
        for idx in self.simulator_indices:
            meta = self.probe_meta[idx]
            sim_markers.append(
                {
                    "probe_id": meta["probe_id"],
                    "gene_symbol": meta["gene_symbol"],
                    "genomic_region": meta["genomic_region"],
                    "chr": meta["chr"],
                    "in_hannum_71": bool(meta["in_hannum_71"]),
                    "dev_r": round(float(meta["dev_r"]), 3),
                    "en_coef": round(float(meta["en_coef"]), 3),
                    "median": round(float(self.dev_medians[idx]), 4),
                    "q05": round(float(self.dev_q05[idx]), 4),
                    "q95": round(float(self.dev_q95[idx]), 4),
                }
            )

        figures = []
        figure_catalog = [
            ("02_mae_vs_cpg_count.png", "CV MAE vs. CpG Count (10 to 5,000)"),
            ("04_predicted_vs_actual_age.png", "Held-Out Predicted vs. Chronological Age"),
            ("06_bootstrap_test_mae_ci.png", "95% Bootstrap Test MAE Confidence Intervals"),
            ("03_cpg_selection_stability.png", "5-Fold CpG Selection Stability (Jaccard)"),
            ("05_residuals_by_age_group.png", "Held-Out Residuals by Age Bracket"),
            ("07_age_acceleration_by_subgroup.png", "Epigenetic Age Acceleration by Sex & Ethnicity"),
            ("01_age_distribution.png", "Chronological Age Distribution (Dev vs. Test)"),
        ]
        for fname, title in figure_catalog:
            if (DOCS_FIGURES_DIR / fname).exists():
                figures.append({"filename": fname, "title": title, "url": f"/figures/{fname}"})

        return {
            "dataset_summary": self.bundle["dataset_summary"],
            "spotlights": spotlights,
            "samples": sorted_samples,
            "simulator_markers": sim_markers,
            "tables": self._benchmark_tables,
            "figures": figures,
        }

    def predict_heldout_sample(self, sample_id: str) -> dict[str, Any]:
        if sample_id not in self.sample_by_id:
            raise KeyError(f"Held-out sample '{sample_id}' not found.")
        rec = self.sample_by_id[sample_id]
        vec = self.x_test_top[rec["row_idx"]].astype(np.float64)
        pred_out = self._predict_vector(vec)
        actual = float(rec["age_years"])
        accel = round(pred_out["primary_predicted_age"] - actual, 2)
        return {
            "source": "held_out_test",
            "sample": {
                "sample_id": rec["sample_id"],
                "age_years": actual,
                "age_group": rec["age_group"],
                "sex": rec["sex"],
                "ethnicity": rec["ethnicity"],
                "matched_cpgs": len(self.probe_ids),
                "total_clock_cpgs": len(self.probe_ids),
            },
            "age_acceleration": accel,
            **pred_out,
        }

    def simulate_profile(
        self,
        *,
        base_sample_id: str | None = None,
        overrides: dict[str, float] | None = None,
        global_shift: float = 0.0,
    ) -> dict[str, Any]:
        if base_sample_id and base_sample_id in self.sample_by_id:
            rec = self.sample_by_id[base_sample_id]
            base_vec = self.x_test_top[rec["row_idx"]].astype(np.float64, copy=True)
            base_label = f"{rec['sample_id']} ({int(round(rec['age_years']))} y)"
            base_actual_age = float(rec["age_years"])
        else:
            base_vec = self.dev_medians.astype(np.float64, copy=True)
            base_label = "Cohort median profile"
            base_actual_age = None

        baseline_out = self._predict_vector(base_vec)
        sim_vec = base_vec.copy()

        # Optional coordinated biological aging shift across top 500 age-correlated markers.
        shift_clamped = float(np.clip(global_shift, -0.35, 0.35))
        if abs(shift_clamped) > 1e-6:
            top_n = min(500, len(sim_vec))
            directions = np.sign(self._dev_r_vec[:top_n])
            weights = np.abs(self._dev_r_vec[:top_n])
            sim_vec[:top_n] = np.clip(sim_vec[:top_n] + shift_clamped * directions * weights, 0.0, 1.0)

        applied_overrides: dict[str, float] = {}
        if overrides:
            for pid, raw_val in overrides.items():
                idx = self.probe_to_idx.get(str(pid))
                if idx is None:
                    continue
                val = float(np.clip(float(raw_val), 0.0, 1.0))
                sim_vec[idx] = val
                applied_overrides[str(pid)] = round(val, 4)

        sim_out = self._predict_vector(sim_vec)
        delta = round(sim_out["primary_predicted_age"] - baseline_out["primary_predicted_age"], 2)
        return {
            "base_label": base_label,
            "base_actual_age": base_actual_age,
            "baseline_predicted_age": baseline_out["primary_predicted_age"],
            "delta_years": delta,
            "global_shift": round(shift_clamped, 3),
            "applied_overrides": applied_overrides,
            **sim_out,
        }

    def predict_uploaded_csv(self, csv_text: str, filename: str = "uploaded.csv") -> dict[str, Any]:
        if not csv_text or not csv_text.strip():
            raise ValueError("Uploaded CSV is empty.")
        df = pd.read_csv(io.StringIO(csv_text))
        if df.empty:
            raise ValueError("Uploaded CSV contains no data rows.")

        row = df.iloc[0]
        sample_id = str(row["sample_id"]) if "sample_id" in df.columns and pd.notna(row["sample_id"]) else filename
        actual_age: float | None = None
        if "age_years" in df.columns and pd.notna(row["age_years"]):
            actual_age = float(row["age_years"])

        vec = self.dev_medians.astype(np.float64, copy=True)
        matched = 0
        for col in df.columns:
            idx = self.probe_to_idx.get(str(col).strip())
            if idx is None:
                continue
            val = row[col]
            if pd.isna(val):
                continue
            fval = float(val)
            if not (0.0 <= fval <= 1.0):
                raise ValueError(f"Beta value for {col} must be in [0, 1], got {fval}.")
            vec[idx] = fval
            matched += 1

        if matched == 0:
            raise ValueError(
                "No recognized CpG clock columns (cgXXXXXXXX) were found in the uploaded CSV."
            )

        pred_out = self._predict_vector(vec)
        accel = round(pred_out["primary_predicted_age"] - actual_age, 2) if actual_age is not None else None
        return {
            "source": "uploaded_csv",
            "sample": {
                "sample_id": sample_id,
                "age_years": actual_age,
                "age_group": "Uploaded",
                "sex": "N/A",
                "ethnicity": "Uploaded sample",
                "matched_cpgs": matched,
                "total_clock_cpgs": len(self.probe_ids),
            },
            "age_acceleration": accel,
            **pred_out,
        }


def make_handler(engine: DemoEngine):
    class DemoRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep server stdout concise during live presentations.
            return

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_file(UI_DIR / "index.html")
                return
            if path in ("/styles.css", "/app.js"):
                self._send_file(UI_DIR / path.lstrip("/"))
                return
            if path.startswith("/figures/"):
                fname = Path(path[len("/figures/") :]).name
                self._send_file(DOCS_FIGURES_DIR / fname)
                return
            if path == "/api/init":
                self._send_json(engine.get_init_payload())
                return
            if path == "/api/sample":
                qs = parse_qs(parsed.query)
                sample_id = (qs.get("id") or [""])[0]
                try:
                    self._send_json(engine.predict_heldout_sample(sample_id))
                except KeyError as err:
                    self._send_json({"error": str(err)}, status=HTTPStatus.NOT_FOUND)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            if length > 25 * 1024 * 1024:
                self._send_json({"error": "Request body exceeds 25 MB limit."}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as err:
                self._send_json({"error": f"Invalid JSON payload: {err}"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                if parsed.path == "/api/simulate":
                    result = engine.simulate_profile(
                        base_sample_id=data.get("base_sample_id"),
                        overrides=data.get("overrides"),
                        global_shift=float(data.get("global_shift", 0.0)),
                    )
                    self._send_json(result)
                    return
                if parsed.path == "/api/upload":
                    result = engine.predict_uploaded_csv(
                        csv_text=str(data.get("csv_text", "")),
                        filename=str(data.get("filename", "uploaded.csv")),
                    )
                    self._send_json(result)
                    return
            except ValueError as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    return DemoRequestHandler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    args = parser.parse_args()

    engine = DemoEngine(args.bundle)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Epigenetic Age Estimation Live Demo running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
