"""Zero-dependency HTTP server for the interactive Epigenetic Age Explorer browser demo.

Uses only Python's standard-library http.server + pre-trained scikit-learn models from
outputs/demo/demo_bundle.joblib (auto-builds the bundle on first run if missing).
"""

from __future__ import annotations

import argparse
import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import webbrowser

import joblib
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent
DEFAULT_BUNDLE = ROOT / "outputs/demo/demo_bundle.joblib"


class DemoEngine:
    """Fast in-memory inference engine across pre-trained CpG panel sizes."""

    def __init__(self, bundle_path: Path = DEFAULT_BUNDLE) -> None:
        if not bundle_path.exists():
            print(f"Demo bundle not found at {bundle_path}; building it now...", flush=True)
            if str(DEMO_DIR) not in sys.path:
                sys.path.insert(0, str(DEMO_DIR))
            from build_demo_bundle import build_bundle

            build_bundle()

        data = joblib.load(bundle_path)
        self.panel_sizes: list[int] = data["panel_sizes"]
        self.model_families: list[str] = data["model_families"]
        self.top_probes: list[str] = [str(p) for p in data["top_probes"]]
        self.probe_to_pos: dict[str, int] = {p: i for i, p in enumerate(self.top_probes)}
        self.col_medians: np.ndarray = np.asarray(data["col_medians"], dtype=np.float64)
        self.dev_mean_age: float = float(data["dev_mean_age"])
        self.biomarkers: list[dict] = data["biomarkers"]
        self.models_by_k: dict[int, dict[str, object]] = data["models_by_k"]
        self.panel_metrics: dict[int, dict[str, dict[str, float]]] = data["panel_metrics"]
        self.test_samples: list[dict] = data["test_samples"]
        self.sample_by_id: dict[str, dict] = {s["sample_id"]: s for s in self.test_samples}
        self.test_betas_top: np.ndarray = np.asarray(data["test_betas_top"], dtype=np.float64)
        self.presets: list[dict] = data["presets"]

    def init_payload(self) -> dict:
        return {
            "panel_sizes": self.panel_sizes,
            "default_k": 5000 if 5000 in self.panel_sizes else max(self.panel_sizes),
            "total_candidate_cpgs": 470_043,
            "dev_mean_age": self.dev_mean_age,
            "presets": self.presets,
            "samples": self.test_samples,
            "biomarkers": self.biomarkers,
            "panel_metrics": {str(k): v for k, v in self.panel_metrics.items()},
        }

    def parse_csv_text(self, csv_text: str) -> tuple[np.ndarray, int, float | None, str]:
        """Parse an uploaded CSV profile (either 2-col probe_id,beta_value or 1-row wide CpG table)."""
        vec = self.col_medians.copy()
        matched = 0
        actual_age: float | None = None
        label = "Uploaded Profile"

        reader = csv.reader(io.StringIO(csv_text.strip()))
        rows = [r for r in reader if any(cell.strip() for cell in r)]
        if len(rows) < 2:
            raise ValueError("CSV must contain a header row and at least one data row.")

        header = [h.strip() for h in rows[0]]
        lower_header = [h.lower() for h in header]

        # Format A: Two-column tall profile (probe_id, beta_value)
        if len(header) >= 2 and lower_header[0] in {"probe_id", "cpg", "id_ref", "ilmnid"}:
            for row in rows[1:]:
                if len(row) < 2:
                    continue
                pid = row[0].strip()
                if pid in self.probe_to_pos:
                    val = float(row[1].strip())
                    if 0.0 <= val <= 1.0:
                        vec[self.probe_to_pos[pid]] = val
                        matched += 1
        else:
            # Format B: Wide single-sample row (sample_id, age_years, cg..., cg...)
            data_row = rows[1]
            for col_name, raw_val in zip(header, data_row):
                cname = col_name.strip()
                clow = cname.lower()
                if clow == "sample_id" and raw_val.strip():
                    label = raw_val.strip()
                elif clow in {"age_years", "age"} and raw_val.strip():
                    try:
                        actual_age = float(raw_val.strip())
                    except ValueError:
                        pass
                elif cname in self.probe_to_pos and raw_val.strip():
                    val = float(raw_val.strip())
                    if 0.0 <= val <= 1.0:
                        vec[self.probe_to_pos[cname]] = val
                        matched += 1

        if matched == 0:
            raise ValueError("No matching CpG probe IDs (e.g. cg16867657) with beta values in [0, 1] found in CSV.")
        return vec, matched, actual_age, label

    def predict(
        self,
        *,
        k: int,
        sample_id: str | None = None,
        custom_csv: str | None = None,
        overrides: dict[str, float] | None = None,
    ) -> dict:
        if k not in self.models_by_k:
            raise ValueError(f"Unsupported CpG panel size k={k}.")

        matched_cpgs = len(self.top_probes)
        if custom_csv:
            base_vec, matched_cpgs, actual_age, label = self.parse_csv_text(custom_csv)
            sample_meta = {
                "sample_id": label,
                "age_years": actual_age,
                "sex": "Custom CSV",
                "ethnicity": f"{matched_cpgs:,} CpGs loaded",
                "source": "Uploaded",
            }
        else:
            sid = sample_id or self.presets[1]["sample_id"]
            if sid not in self.sample_by_id:
                raise ValueError(f"Unknown test sample_id '{sid}'.")
            info = self.sample_by_id[sid]
            base_vec = self.test_betas_top[info["index"]].copy()
            sample_meta = info

        mod_vec = base_vec.copy()
        applied_overrides: dict[str, float] = {}
        if overrides:
            for pid, val in overrides.items():
                if pid in self.probe_to_pos:
                    clipped = float(np.clip(float(val), 0.0, 1.0))
                    mod_vec[self.probe_to_pos[pid]] = clipped
                    applied_overrides[pid] = clipped

        models = self.models_by_k[k]
        x_base = base_vec[:k].reshape(1, -1)
        x_mod = mod_vec[:k].reshape(1, -1)

        predictions = []
        for family in self.model_families:
            est = models[family]
            if family == "Mean age":
                pred_base = float(est.predict(x_base[:, :1])[0])
                pred_now = float(est.predict(x_mod[:, :1])[0])
            else:
                pred_base = float(est.predict(x_base)[0])
                pred_now = float(est.predict(x_mod)[0])

            actual = sample_meta["age_years"]
            predictions.append(
                {
                    "model": family,
                    "predicted_age": pred_now,
                    "base_predicted_age": pred_base,
                    "slider_delta": pred_now - pred_base,
                    "error_years": (pred_now - actual) if actual is not None else None,
                    "abs_error_years": abs(pred_now - actual) if actual is not None else None,
                    "overall_test_mae": self.panel_metrics[k][family]["test_mae"],
                    "overall_test_r2": self.panel_metrics[k][family]["test_r2"],
                }
            )

        biomarker_values = []
        for bm in self.biomarkers:
            pos = bm["pos"]
            biomarker_values.append(
                {
                    **bm,
                    "in_active_panel": pos < k,
                    "actual_beta": float(base_vec[pos]),
                    "current_beta": float(mod_vec[pos]),
                    "is_modified": bm["probe_id"] in applied_overrides,
                }
            )

        return {
            "k": k,
            "reduction_pct": round(100.0 * (1.0 - k / 470_043), 3),
            "sample": sample_meta,
            "has_overrides": bool(applied_overrides),
            "predictions": predictions,
            "biomarkers": biomarker_values,
        }

    def export_sample_csv(self, sample_id: str) -> tuple[str, str]:
        if sample_id not in self.sample_by_id:
            raise ValueError(f"Unknown sample_id '{sample_id}'.")
        info = self.sample_by_id[sample_id]
        vec = self.test_betas_top[info["index"]]
        buf = io.StringIO()
        buf.write("probe_id,beta_value\n")
        for pid, val in zip(self.top_probes, vec):
            buf.write(f"{pid},{val:.5f}\n")
        age_int = int(round(info["age_years"]))
        return f"profile_{sample_id}_age{age_int}.csv", buf.getvalue()


def make_handler(engine: DemoEngine):
    index_path = DEMO_DIR / "index.html"

    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return  # Keep terminal output quiet and clean during live demo.

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = index_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/api/init":
                self._send_json(engine.init_payload())
                return

            if self.path.startswith("/api/export/"):
                sid = self.path.split("/api/export/", 1)[1].split("?", 1)[0].strip()
                try:
                    filename, content = engine.export_sample_csv(sid)
                except ValueError as err:
                    self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)
                    return
                raw = content.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                result = engine.predict(
                    k=int(body.get("k", 5000)),
                    sample_id=body.get("sample_id"),
                    custom_csv=body.get("custom_csv"),
                    overrides=body.get("overrides"),
                )
                self._send_json(result)
            except (ValueError, KeyError, json.JSONDecodeError) as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)

    return DemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--open-browser", action="store_true", help="Open the demo URL in the default browser")
    args = parser.parse_args()

    engine = DemoEngine(args.bundle)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Epigenetic Age Explorer is live at {url}", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
