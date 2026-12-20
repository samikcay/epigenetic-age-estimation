# Data notes

## Source

- Accession: [NCBI GEO GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279).
- Study: Hannum et al. (2013), *Genome-wide methylation profiles reveal quantitative views of human aging rates*.
- Publication: https://doi.org/10.1016/j.molcel.2012.10.016
- Data type: processed whole-blood DNA methylation beta values and corresponding sample metadata, including chronological age.
- Source study size: 656 samples measured on the Illumina HumanMethylation450 platform (470,043 `cg` probes in the processed GEO series matrix; 0 missing values).

## Local storage

```text
data/raw/         Original downloaded data and sample metadata
data/processed/   Matched sample-by-CpG tables (.npz for full 450K, .csv for small pilots)
```

All content under `data/` except this README is ignored by Git. Keep participant-level data and metadata local.

## Download and prepare

Use the [official GEO series matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/GSE40279_series_matrix.txt.gz), which includes chronological ages and processed beta values in the same gzip archive.

### Full dataset (~1.18 GiB / 1,237,679,628 bytes)

```powershell
.venv\Scripts\python.exe download_gse40279.py --workers 8 --chunk-mb 16
.venv\Scripts\python.exe prepare_gse40279.py data/raw/GSE40279_series_matrix.txt.gz data/processed/gse40279_full.npz --all-probes
```

- Verified full archive size: `1,237,679,628` bytes
- Verified full archive SHA-256: `1f6ef8b5ce08f9a5f1c09b047b36d1f3342757b6e8e19dce0398581bb76807eb`
- Prepared binary matrix: `data/processed/gse40279_full.npz` (656 samples x 470,043 CpG probes, `float32`, ~1.19 GB)

### 50-probe pilot subset (256 KiB)

```powershell
.venv\Scripts\python.exe download_gse40279.py --pilot
.venv\Scripts\python.exe prepare_gse40279.py data/raw/GSE40279_series_matrix.first256k.gz data/processed/gse40279_pilot_50.csv --probes 50
```

- Verified pilot prefix SHA-256: `25d4c5828254d51649a8dc5acafe20bf43890c91b5dbd5a88fb40738ea515f58`

### Platform annotation & Hannum (2013) reference

```powershell
.venv\Scripts\python.exe download_gse40279.py --annotations
```

- Illumina HumanMethylation450 v1.1 manifest (`GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz`, `63,979,757` bytes) SHA-256: `df3d5009d9b5b878507ba330bbcd7d2012455f6d0aa92c2df897f53a28452c33`
- Hannum et al. (2013) 71-marker epigenetic clock reference (`hannum_2013_71_cpgs.csv`, 69 `cg` probes + 2 non-CpG `ch` probes).

The parser matches ages to beta-value columns using GEO sample accessions (`sample_id`), sorts samples deterministically by accession, and checks that all beta values fall within `[0, 1]`.
