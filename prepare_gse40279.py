"""Build a sample-by-CpG pilot table from the public GEO series matrix."""

import argparse
import csv
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(source: Path, destination: Path, probe_limit: int) -> None:
    """Read the metadata and the first requested number of CpG rows."""
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(stream, delimiter="\t")
        metadata_ids: list[str] = []
        age_values: list[str] = []
        for row in records:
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

        if len(metadata_ids) != 656 or len(age_values) != len(metadata_ids):
            raise ValueError("Expected ages and GEO accessions for all 656 samples.")
        if len(set(metadata_ids)) != len(metadata_ids):
            raise ValueError("The metadata contains duplicate sample accessions.")

        age_by_id = {
            sample: float(value.split(":", 1)[1])
            for sample, value in zip(metadata_ids, age_values, strict=True)
        }
        column, *sample_ids = next(records, [""])
        if column != "ID_REF" or len(sample_ids) != len(age_by_id):
            raise ValueError("Unexpected GEO matrix header.")
        if set(sample_ids) != set(age_by_id):
            raise ValueError("Matrix sample accessions do not match the metadata.")

        beta = np.empty((len(sample_ids), probe_limit), dtype=np.float32)
        probes: list[str] = []
        for row in records:
            if not row or not re.fullmatch(r"cg\d{8}", row[0]):
                continue
            if len(row) != len(sample_ids) + 1:
                raise ValueError("A CpG row does not contain all expected samples.")
            beta[:, len(probes)] = [
                np.nan if value in {"", "NA", "NaN", "null"} else float(value)
                for value in row[1:]
            ]
            probes.append(row[0])
            if len(probes) == probe_limit:
                break

    if len(probes) != probe_limit or len(set(probes)) != probe_limit:
        raise ValueError("The source did not provide the requested number of unique CpGs.")
    if np.any((beta < 0) | (beta > 1)):
        raise ValueError("Expected methylation beta values in the interval [0, 1].")

    table = pd.DataFrame(beta, columns=probes)
    table.insert(0, "age_years", [age_by_id[sample] for sample in sample_ids])
    table.insert(0, "sample_id", sample_ids)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    print(f"Saved a pilot table with {len(table)} samples and {len(probes)} CpGs.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="GEO series matrix .txt.gz or its prefix")
    parser.add_argument("destination", type=Path, help="Output CSV path")
    parser.add_argument("--probes", type=int, default=5000)
    args = parser.parse_args()
    if args.probes < 1:
        parser.error("--probes must be positive")
    try:
        prepare(args.source, args.destination, args.probes)
    except EOFError:
        parser.error("The gzip prefix ended early. Provide more bytes or request fewer CpGs.")
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
