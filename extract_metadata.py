"""Extract per-sample covariates (sex, ethnicity, plate, source) from the GSE40279 series matrix header."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import pandas as pd

# GEO "!Sample_characteristics_ch1" keys mapped to output column names.
CHARACTERISTIC_COLUMNS = {
    "age (y)": "age_years",
    "gender": "sex",
    "ethnicity": "ethnicity",
    "plate": "plate",
    "source": "source",
    "tissue": "tissue",
}


def extract_metadata(source: Path) -> pd.DataFrame:
    """Read only the metadata header block (stops before the beta-value table)."""
    sample_ids: list[str] = []
    columns: dict[str, list[str]] = {}
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            label, *values = next(csv.reader([raw_line], delimiter="\t"))
            if label == "!Sample_geo_accession":
                sample_ids = values
            elif label == "!Sample_characteristics_ch1" and values and ": " in values[0]:
                key = values[0].split(": ", 1)[0]
                if key in CHARACTERISTIC_COLUMNS and all(v.startswith(f"{key}: ") for v in values):
                    columns[CHARACTERISTIC_COLUMNS[key]] = [v.split(": ", 1)[1].strip() for v in values]
            elif label.lower() == "!series_matrix_table_begin":
                break

    if not sample_ids:
        raise ValueError("No !Sample_geo_accession row found in the series matrix header.")
    for name, values in columns.items():
        if len(values) != len(sample_ids):
            raise ValueError(f"Characteristic '{name}' does not cover all {len(sample_ids)} samples.")

    table = pd.DataFrame({"sample_id": sample_ids, **columns})
    if "age_years" in table:
        table["age_years"] = table["age_years"].astype(float)
    if table["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample accessions in metadata.")
    return table.sort_values("sample_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=Path("data/raw/GSE40279_series_matrix.txt.gz"),
        help="GEO series matrix .txt.gz (a prefix such as the 256 KiB pilot also works)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/gse40279_sample_metadata.csv"),
        help="Output CSV (participant-level; kept out of Git)",
    )
    args = parser.parse_args()
    table = extract_metadata(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Saved metadata for {len(table)} samples to {args.output}")
    for column in ("sex", "ethnicity", "plate", "source"):
        if column in table:
            counts = table[column].value_counts().to_dict()
            print(f"  {column}: {counts}")


if __name__ == "__main__":
    main()
