# Data notes

## Source

- Accession: [NCBI GEO GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279).
- Study: Hannum et al. (2013), *Genome-wide methylation profiles reveal quantitative views of human aging rates*.
- Publication: https://doi.org/10.1016/j.molcel.2012.10.016
- Data type: processed whole-blood DNA methylation beta values and corresponding sample metadata, including chronological age.
- Source study size: 656 samples measured on the Illumina HumanMethylation450 platform.

## Local storage

```text
data/raw/         Original downloaded data and sample metadata
data/processed/   Matched sample-by-CpG tables
```

All content under `data/` except this README is ignored by Git. Keep participant-level data and metadata local. Record download URLs, retrieval dates, checksums, preprocessing choices, exclusions, and final sample counts when implementing the analysis.

## Download and prepare

Use the [official GEO series matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/GSE40279_series_matrix.txt.gz), which includes the ages and processed beta values in the same gzip file. From the repository root, download the first 256 KiB to reproduce the 50-probe pilot:

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe --fail --location --range 0-262143 --max-filesize 262144 --output data/raw/GSE40279_series_matrix.first256k.gz https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/GSE40279_series_matrix.txt.gz
```

SHA-256 of the pilot download: `25d4c5828254d51649a8dc5acafe20bf43890c91b5dbd5a88fb40738ea515f58`.

Follow the commands in the [project README](../README.md) to create the pilot. To use more probes, download the full file (about 1.2 GB), pass its path to `prepare_gse40279.py`, and set `--probes` to the desired count. The parser matches ages to beta-value columns using GEO sample accessions. Each output row is one sample. `age_years` is the target and the `cg` columns are the measurements. `sample_id` is used for identification and reproducible ordering.
