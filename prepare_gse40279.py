"""Build a sample-by-CpG table (.npz or .csv) from the public GEO GSE40279 series matrix."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path
import re
import time

import numpy as np

from dataset_io import CPG_PATTERN, save_dataset, validate_dataset

MISSING_TOKENS = {"", "NA", "NaN", "null", "NULL", "nan"}
EXPECTED_GSE40279_SAMPLES = 656


def _parse_beta_row(raw_line: str, n_samples: int) -> tuple[str | None, np.ndarray | None]:
    """Parse a single GEO series matrix row quickly, falling back to csv.reader when needed."""
    tab_pos = raw_line.find("\t")
    if tab_pos == -1:
        return None, None

    probe_raw = raw_line[:tab_pos].strip()
    if probe_raw.startswith('"') and probe_raw.endswith('"'):
        probe_id = probe_raw[1:-1]
    else:
        probe_id = probe_raw

    if not CPG_PATTERN.fullmatch(probe_id):
        return None, None

    rest = raw_line[tab_pos + 1 :].rstrip("\r\n")
    # Fast C-level path for clean numeric rows without missing markers or quotes.
    if (
        '"' not in rest
        and "\t\t" not in rest
        and not rest.startswith("\t")
        and not rest.endswith("\t")
        and "N" not in rest
        and "n" not in rest
    ):
        values = np.fromstring(rest, dtype=np.float32, sep="\t")
        if values.size == n_samples:
            return probe_id, values

    # Safe fallback for rows with missing tokens, quotes, or irregular whitespace.
    parsed = next(csv.reader([raw_line], delimiter="\t"))
    if len(parsed) != n_samples + 1:
        raise ValueError(f"CpG row {probe_id} does not contain all {n_samples} expected samples.")
    values = np.array(
        [np.nan if token in MISSING_TOKENS else float(token) for token in parsed[1:]],
        dtype=np.float32,
    )
    return probe_id, values


def prepare(
    source: Path,
    destination: Path,
    probe_limit: int | None,
    *,
    compress: bool = False,
    expected_samples: int | None = EXPECTED_GSE40279_SAMPLES,
) -> None:
    """Read metadata and requested CpG rows (or all rows if probe_limit is None)."""
    started = time.perf_counter()
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as stream:
        metadata_ids: list[str] = []
        age_values: list[str] = []

        for raw_line in stream:
            if not raw_line.strip():
                continue
            row = next(csv.reader([raw_line], delimiter="\t"))
            if not row:
                continue
            label, *values = row
            if label == "!Sample_geo_accession":
                metadata_ids = values
            elif label == "!Sample_characteristics_ch1" and values:
                if all(value.startswith("age (y): ") for value in values):
                    age_values = values
            elif label.lower() == "!series_matrix_table_begin":
                break

        if not metadata_ids or len(age_values) != len(metadata_ids):
            raise ValueError("Expected matching ages and GEO accessions in series matrix metadata.")
        if expected_samples is not None and len(metadata_ids) != expected_samples:
            raise ValueError(f"Expected ages and GEO accessions for all {expected_samples} samples.")
        if len(set(metadata_ids)) != len(metadata_ids):
            raise ValueError("The metadata contains duplicate sample accessions.")

        age_by_id = {
            sample: float(value.split(":", 1)[1])
            for sample, value in zip(metadata_ids, age_values, strict=True)
        }

        header_line = stream.readline()
        header_row = next(csv.reader([header_line], delimiter="\t")) if header_line else [""]
        column, *sample_ids = header_row
        if column != "ID_REF" or len(sample_ids) != len(age_by_id):
            raise ValueError("Unexpected GEO matrix header.")
        if set(sample_ids) != set(age_by_id):
            raise ValueError("Matrix sample accessions do not match the metadata.")

        n_samples = len(sample_ids)
        probes: list[str] = []

        if probe_limit is not None:
            beta = np.empty((n_samples, probe_limit), dtype=np.float32)
            for raw_line in stream:
                if raw_line.startswith("!series_matrix_table_end"):
                    break
                probe_id, values = _parse_beta_row(raw_line, n_samples)
                if probe_id is None or values is None:
                    continue
                beta[:, len(probes)] = values
                probes.append(probe_id)
                if len(probes) == probe_limit:
                    break
        else:
            probe_rows: list[np.ndarray] = []
            for raw_line in stream:
                if raw_line.startswith("!series_matrix_table_end"):
                    break
                probe_id, values = _parse_beta_row(raw_line, n_samples)
                if probe_id is None or values is None:
                    continue
                probes.append(probe_id)
                probe_rows.append(values)
                if len(probes) % 100_000 == 0:
                    elapsed = time.perf_counter() - started
                    print(f"Parsed {len(probes):,} CpG probes ({elapsed:.1f}s)...", flush=True)

            if not probe_rows:
                raise ValueError("No CpG rows were found in the GEO series matrix.")
            # Build (n_samples, n_probes) matrix directly without extra intermediate copies.
            beta = np.empty((n_samples, len(probe_rows)), dtype=np.float32)
            for col_idx, row_vals in enumerate(probe_rows):
                beta[:, col_idx] = row_vals
            probe_rows.clear()

    if probe_limit is not None and len(probes) != probe_limit:
        raise ValueError(
            f"The source provided {len(probes)} CpGs, fewer than the requested {probe_limit}."
        )
    if len(set(probes)) != len(probes):
        raise ValueError("The source contains duplicate CpG probe IDs.")

    ages = np.array([age_by_id[sample] for sample in sample_ids], dtype=np.float64)
    dataset = validate_dataset(
        sample_ids=np.asarray(sample_ids, dtype=str),
        age_years=ages,
        probe_ids=np.asarray(probes, dtype=str),
        beta=beta,
    )
    save_dataset(destination, dataset, compress=compress)
    elapsed = time.perf_counter() - started
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(
        f"Saved {dataset.n_samples} samples x {dataset.n_probes:,} CpGs "
        f"to {destination} ({size_mb:.1f} MB) in {elapsed:.1f}s."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="GEO series matrix .txt.gz or its prefix")
    parser.add_argument("destination", type=Path, help="Output path (.npz recommended for full 450K, or .csv)")
    parser.add_argument(
        "--probes",
        type=int,
        default=5000,
        help="Number of CpG probes to read, or 0 to read all probes in the file (default: 5000)",
    )
    parser.add_argument(
        "--all-probes",
        action="store_true",
        help="Read all CpG probes in the file (equivalent to --probes 0)",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Compress .npz output (smaller file on disk, slightly slower save/load)",
    )
    args = parser.parse_args()

    if args.all_probes or args.probes == 0:
        probe_limit = None
    elif args.probes < 0:
        parser.error("--probes must be >= 0 (use 0 or --all-probes for all CpGs)")
    else:
        probe_limit = args.probes

    try:
        prepare(args.source, args.destination, probe_limit, compress=args.compress)
    except EOFError:
        parser.error("The gzip prefix ended early. Provide more bytes or request fewer CpGs.")
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
