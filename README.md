# Human Age Estimation from DNA Methylation Profiles

Bioinformatics term project: **Human Age Estimation from DNA Methylation Profiles Using Feature Selection and Regression Models**.

The initial Python workflow prepares a pilot table from GSE40279 and compares age estimation models. The first run used 656 samples and 50 CpG sites. The project scope and references are in [the project proposal](docs/project-proposal.md).

## Research objective

Estimate chronological age from blood DNA methylation profiles and measure the trade-off between prediction error and the number of CpG sites used. Compare Elastic Net and Random Forest regression against a mean-age baseline.

## Run the pilot

Run from the repository root with Python 3.12. The [data notes](data/README.md) include the pilot download command and the full source link.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe prepare_gse40279.py data/raw/GSE40279_series_matrix.first256k.gz data/processed/gse40279_pilot_50.csv --probes 50
.venv\Scripts\python.exe train.py data/processed/gse40279_pilot_50.csv --output outputs/gse40279_pilot_50_cv.csv
```

The preparer uses the first requested CpG rows in the source file. This fixed pilot subset is independent of age. It is a starting point for testing the analysis on real data.

The trainer keeps 20% of the people for final testing. On the other 80%, it makes five training and validation splits and reports mean absolute error (MAE), the average size of an age prediction error in years. It fits missing-value replacement, CpG selection and any scaling inside each training fold. Elastic Net and Random Forest use the same splits as the mean-age baseline. CpG counts larger than the input table are skipped.

The pilot metrics CSV contains one row per tested model configuration. After choosing the final analysis, run `train.py` with `--evaluate-test` and a new output path to report the final held-out MAE, RMSE and R-squared for the selected model and the baseline. A larger probe set, CpG selection stability and error by age range remain follow-up experiments.

### First pilot result

| Model | CpG sites used | Development CV MAE (years) |
| --- | ---: | ---: |
| Mean age | 0 | 11.55 |
| Elastic Net | 50 | 9.18 |
| Random Forest | 25 | 9.26 |

Each row shows the lowest mean validation error for that model among the tested settings. This within-cohort pilot used 524 samples for cross-validation and kept 132 samples for final testing.

## Repository layout

```text
.
|-- .gitattributes
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- prepare_gse40279.py
|-- train.py
|-- data/
|   `-- README.md
`-- docs/
    `-- project-proposal.md
```

## Data and generated files

See [the data notes](data/README.md) for the verified dataset source and intended local storage. Dataset downloads, participant-level metadata, processed data, trained models, environments, caches, and generated experiment outputs are excluded by `.gitignore`. Small, deliberately prepared summary figures and tables may later be committed under `docs/`.

## References

- Hannum et al. (2013), [Genome-wide methylation profiles reveal quantitative views of human aging rates](https://doi.org/10.1016/j.molcel.2012.10.016).
- NCBI GEO, [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279).
- scikit-learn, [Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html) and [preventing data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
