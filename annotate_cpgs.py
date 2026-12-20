"""Annotate top age-associated CpGs with Illumina 450K (GPL13534) metadata and Hannum (2013) overlap."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import pandas as pd


def _dedup_semicolon(value: str, *, empty_label: str) -> str:
    tokens = [part.strip() for part in value.split(";") if part.strip()]
    if not tokens:
        return empty_label
    seen: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.append(token)
    return ";".join(seen)


def load_illumina_450k_annotations(manifest_gz: Path, target_probes: set[str]) -> dict[str, dict[str, str]]:
    """Stream the Illumina 450K GPL13534 CSV.gz manifest and extract metadata for target CpGs."""
    annotations: dict[str, dict[str, str]] = {}
    with gzip.open(manifest_gz, "rt", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header: list[str] | None = None
        for row in reader:
            if row and row[0] == "IlmnID":
                header = row
                break
        if header is None:
            raise ValueError(f"Could not find 'IlmnID' header row in {manifest_gz}.")

        col_idx = {name: i for i, name in enumerate(header)}
        required = ("IlmnID", "CHR", "MAPINFO", "UCSC_RefGene_Name", "UCSC_RefGene_Group", "Relation_to_UCSC_CpG_Island")
        missing_cols = [col for col in required if col not in col_idx]
        if missing_cols:
            raise ValueError(f"Manifest {manifest_gz} missing expected columns: {missing_cols}")

        i_id = col_idx["IlmnID"]
        i_chr = col_idx["CHR"]
        i_pos = col_idx["MAPINFO"]
        i_gene = col_idx["UCSC_RefGene_Name"]
        i_grp = col_idx["UCSC_RefGene_Group"]
        i_isl = col_idx["Relation_to_UCSC_CpG_Island"]

        for row in reader:
            if not row:
                continue
            probe_id = row[0]
            if probe_id.startswith("["):
                break
            if probe_id not in target_probes:
                continue
            if len(row) <= max(i_chr, i_pos, i_gene, i_grp, i_isl):
                continue
            annotations[probe_id] = {
                "chr": row[i_chr].strip() or "NA",
                "position_hg19": row[i_pos].strip() or "NA",
                "gene_symbol": _dedup_semicolon(row[i_gene], empty_label="Intergenic"),
                "genomic_region": _dedup_semicolon(row[i_grp], empty_label="Intergenic"),
                "cpg_island_relation": row[i_isl].strip() or "OpenSea",
            }
            if len(annotations) == len(target_probes):
                break
    return annotations


def load_hannum_71(hannum_csv: Path) -> dict[str, float]:
    """Load the published Hannum et al. (2013) 71-marker epigenetic clock table."""
    df = pd.read_csv(hannum_csv)
    if not {"CpGmarker", "CoefficientTraining"}.issubset(df.columns):
        raise ValueError(f"Expected CpGmarker and CoefficientTraining columns in {hannum_csv}.")
    return {
        str(row["CpGmarker"]).strip(): float(row["CoefficientTraining"])
        for _, row in df.iterrows()
    }


def annotate_results(
    *,
    manifest_gz: Path,
    hannum_csv: Path,
    eda_top_csv: Path,
    final_cpgs_csv: Path,
    cpg_freq_csv: Path,
    output_dir: Path,
    docs_tables_dir: Path | None = None,
    top_n: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    eda_top = pd.read_csv(eda_top_csv)
    final_cpgs = pd.read_csv(final_cpgs_csv)
    cpg_freq = pd.read_csv(cpg_freq_csv)
    hannum_map = load_hannum_71(hannum_csv)
    hannum_cg_set = {p for p in hannum_map if p.startswith("cg")}

    target_probes = (
        set(eda_top["probe_id"].astype(str))
        | set(final_cpgs["probe_id"].astype(str))
        | hannum_cg_set
    )
    annot_map = load_illumina_450k_annotations(manifest_gz, target_probes)

    def _enrich(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        probes = out["probe_id"].astype(str)
        out["gene_symbol"] = [annot_map.get(p, {}).get("gene_symbol", "Unknown") for p in probes]
        out["genomic_region"] = [annot_map.get(p, {}).get("genomic_region", "Unknown") for p in probes]
        out["chr"] = [annot_map.get(p, {}).get("chr", "NA") for p in probes]
        out["position_hg19"] = [annot_map.get(p, {}).get("position_hg19", "NA") for p in probes]
        out["cpg_island_relation"] = [annot_map.get(p, {}).get("cpg_island_relation", "Unknown") for p in probes]
        out["in_hannum_71"] = [p in hannum_map for p in probes]
        out["hannum_2013_coef"] = [hannum_map.get(p, float("nan")) for p in probes]
        return out

    annotated_final = _enrich(final_cpgs)

    # Build a compact top-N table combining dev correlation, Elastic Net weight, RF importance, and 5-fold frequency.
    en_df = final_cpgs.loc[final_cpgs["model"] == "Elastic Net"].set_index("probe_id")
    rf_df = final_cpgs.loc[final_cpgs["model"] == "Random Forest"].set_index("probe_id")
    freq_k50 = cpg_freq.loc[cpg_freq["cpg_count"] == 50].set_index("probe_id")

    top_df = eda_top.head(top_n).copy()
    top_df = _enrich(top_df)
    top_df["cv_folds_selected_at_k50"] = [
        int(freq_k50.loc[p, "folds_selected"]) if p in freq_k50.index else 0
        for p in top_df["probe_id"]
    ]
    top_df["elastic_net_weight"] = [
        float(en_df.loc[p, "model_weight_or_importance"]) if p in en_df.index else float("nan")
        for p in top_df["probe_id"]
    ]
    top_df["rf_importance"] = [
        float(rf_df.loc[p, "model_weight_or_importance"]) if p in rf_df.index else float("nan")
        for p in top_df["probe_id"]
    ]

    summary_cols = [
        "rank",
        "probe_id",
        "gene_symbol",
        "genomic_region",
        "chr",
        "position_hg19",
        "cpg_island_relation",
        "pearson_r_dev",
        "cv_folds_selected_at_k50",
        "elastic_net_weight",
        "rf_importance",
        "in_hannum_71",
        "hannum_2013_coef",
    ]
    top_summary = top_df[summary_cols]

    # Compute Hannum et al. (2013) overlap across feature subset sizes k (CV core & union + final dev sets).
    overlap_rows = []
    for k, grp in cpg_freq.groupby("cpg_count", sort=True):
        union_set = set(grp["probe_id"].astype(str))
        core_set = set(grp.loc[grp["fold_fraction"] >= 0.999, "probe_id"].astype(str))
        union_hits = len(union_set & hannum_cg_set)
        core_hits = len(core_set & hannum_cg_set)
        overlap_rows.append(
            {
                "subset": f"CV top-{int(k)} (core 5/5 folds)",
                "subset_size": len(core_set),
                "hannum_cg_overlap": core_hits,
                "pct_of_hannum_cg": 100.0 * core_hits / len(hannum_cg_set),
                "pct_of_subset": 100.0 * core_hits / max(len(core_set), 1),
            }
        )
        overlap_rows.append(
            {
                "subset": f"CV top-{int(k)} (any fold union)",
                "subset_size": len(union_set),
                "hannum_cg_overlap": union_hits,
                "pct_of_hannum_cg": 100.0 * union_hits / len(hannum_cg_set),
                "pct_of_subset": 100.0 * union_hits / max(len(union_set), 1),
            }
        )

    for model_name, grp in final_cpgs.groupby("model", sort=False):
        all_set = set(grp["probe_id"].astype(str))
        nz_set = set(grp.loc[grp["is_nonzero"] == True, "probe_id"].astype(str))
        all_hits = len(all_set & hannum_cg_set)
        nz_hits = len(nz_set & hannum_cg_set)
        overlap_rows.append(
            {
                "subset": f"Final {model_name} (all selected k={len(all_set)})",
                "subset_size": len(all_set),
                "hannum_cg_overlap": all_hits,
                "pct_of_hannum_cg": 100.0 * all_hits / len(hannum_cg_set),
                "pct_of_subset": 100.0 * all_hits / max(len(all_set), 1),
            }
        )
        if len(nz_set) != len(all_set):
            overlap_rows.append(
                {
                    "subset": f"Final {model_name} (non-zero weights)",
                    "subset_size": len(nz_set),
                    "hannum_cg_overlap": nz_hits,
                    "pct_of_hannum_cg": 100.0 * nz_hits / len(hannum_cg_set),
                    "pct_of_subset": 100.0 * nz_hits / max(len(nz_set), 1),
                }
            )

    overlap_df = pd.DataFrame(overlap_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_final.to_csv(output_dir / "gse40279_annotated_final_cpgs.csv", index=False, float_format="%.6f")
    top_summary.to_csv(output_dir / "gse40279_top_annotated_cpgs.csv", index=False, float_format="%.6f")
    overlap_df.to_csv(output_dir / "gse40279_hannum_overlap.csv", index=False, float_format="%.2f")

    if docs_tables_dir is not None:
        docs_tables_dir.mkdir(parents=True, exist_ok=True)
        top_summary.to_csv(docs_tables_dir / "gse40279_top_annotated_cpgs.csv", index=False, float_format="%.6f")
        overlap_df.to_csv(docs_tables_dir / "gse40279_hannum_overlap.csv", index=False, float_format="%.2f")

    print(f"Annotated {len(annot_map):,}/{len(target_probes):,} target CpG probes from {manifest_gz.name}.")
    print("\nTop 15 age-correlated CpGs (development set) with Illumina 450K gene annotations:")
    print(
        top_summary.head(15)[
            ["rank", "probe_id", "gene_symbol", "genomic_region", "chr", "pearson_r_dev", "in_hannum_71"]
        ].to_string(index=False, float_format=lambda v: f"{v:.3f}")
    )
    n_non_cg = len(hannum_map) - len(hannum_cg_set)
    print(
        f"\nOverlap with Hannum et al. (2013) {len(hannum_map)}-marker clock "
        f"({len(hannum_cg_set)} cg probes + {n_non_cg} non-CpG probes):"
    )
    print(overlap_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return top_summary, overlap_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"),
    )
    parser.add_argument(
        "--hannum",
        type=Path,
        default=Path("data/raw/hannum_2013_71_cpgs.csv"),
    )
    parser.add_argument(
        "--eda-top",
        type=Path,
        default=Path("outputs/full_gse40279/eda/eda_top_cpgs_dev.csv"),
    )
    parser.add_argument(
        "--final-cpgs",
        type=Path,
        default=Path("outputs/full_gse40279/gse40279_full_test_final_cpgs.csv"),
    )
    parser.add_argument(
        "--cpg-freq",
        type=Path,
        default=Path("outputs/full_gse40279/gse40279_full_test_cpg_frequency.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/full_gse40279/annotations"),
    )
    parser.add_argument(
        "--docs-tables-dir",
        type=Path,
        default=None,
        help="Optional directory (e.g. docs/tables) to also export compact summary tables",
    )
    parser.add_argument("--top-n", type=int, default=25)
    args = parser.parse_args()
    annotate_results(
        manifest_gz=args.manifest,
        hannum_csv=args.hannum,
        eda_top_csv=args.eda_top,
        final_cpgs_csv=args.final_cpgs,
        cpg_freq_csv=args.cpg_freq,
        output_dir=args.output_dir,
        docs_tables_dir=args.docs_tables_dir,
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
