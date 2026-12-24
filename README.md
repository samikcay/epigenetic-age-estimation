# Human Age Estimation from DNA Methylation Profiles

Bioinformatics term project: **Human Age Estimation from DNA Methylation Profiles Using Feature Selection and Regression Models**.

The Python workflow downloads and prepares the full public NCBI GEO GSE40279 cohort (656 whole-blood samples x 470,043 CpG sites), runs exploratory data analysis, compares leakage-free age estimation models across feature subset sizes, measures CpG selection stability across validation folds, and evaluates final models on an untouched 20% held-out test set. Project scope and references are in [the project proposal](docs/project-proposal.md).

## Research objective

Estimate chronological age from whole-blood DNA methylation profiles and measure the trade-off between prediction error and the number of CpG sites used. Compare Elastic Net and Random Forest regression against a mean-age baseline, assess CpG selection stability across CV folds, and analyze prediction residuals across age brackets.

## Quick start (full GSE40279 workflow)

Run from the repository root with Python 3.12. See [the data notes](data/README.md) for checksums and pilot download options.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe download_gse40279.py --workers 8 --chunk-mb 16
.venv\Scripts\python.exe run_full_pipeline.py --evaluate-test
```

Individual steps can also be run directly:

```powershell
.venv\Scripts\python.exe prepare_gse40279.py data/raw/GSE40279_series_matrix.txt.gz data/processed/gse40279_full.npz --all-probes
.venv\Scripts\python.exe eda.py data/processed/gse40279_full.npz --output-dir outputs/full_gse40279/eda
.venv\Scripts\python.exe train.py data/processed/gse40279_full.npz --output outputs/full_gse40279/gse40279_full_test.csv --evaluate-test
.venv\Scripts\python.exe plot_results.py --metrics outputs/full_gse40279/gse40279_full_test.csv --eda-dir outputs/full_gse40279/eda --figures-dir outputs/full_gse40279/figures
.venv\Scripts\python.exe download_gse40279.py --annotations
.venv\Scripts\python.exe annotate_cpgs.py --docs-tables-dir docs/tables
```

Optional extended model comparison (`SVR`, `Gradient Boosting`, wider Elastic Net grid, bootstrap CIs, and sex/ethnicity subgroup analysis; ~5 min):

```powershell
.venv\Scripts\python.exe extract_metadata.py
.venv\Scripts\python.exe train.py data/processed/gse40279_full.npz --output outputs/extended/gse40279_extended_test.csv --evaluate-test --extended
.venv\Scripts\python.exe plot_results.py --metrics outputs/extended/gse40279_extended_test.csv --eda-dir outputs/full_gse40279/eda --figures-dir outputs/extended/figures
.venv\Scripts\python.exe statistical_analysis.py --results-prefix outputs/extended/gse40279_extended_test --figures-dir outputs/extended/figures
```

Interactive browser demo (**Epigenetic Age Explorer** — see [demo notes (TR)](demo/README.md) for presentation usage):

```powershell
.venv\Scripts\python.exe demo\app.py --open-browser
```

## Methodology and leakage prevention

- **Split:** 80% development (`n=524`) and 20% untouched held-out test (`n=132`), stratified by age quantiles (`SEED=42`).
- **Cross-validation:** 5-fold age-stratified CV on the development set.
- **In-fold preprocessing:** Median imputation, univariate `f_regression` CpG ranking, and `StandardScaler` (for Elastic Net) are fitted strictly inside each training fold.
- **Models and grids:**
  - `Mean age`: `DummyRegressor(strategy="mean")`
  - `Elastic Net`: `alpha in {0.01, 0.1, 1.0}`, `l1_ratio in {0.1, 0.5, 0.9}`
  - `Random Forest`: `n_estimators=200`, `max_features="sqrt"`, `min_samples_leaf=3`
  - CpG subset sizes: `10, 25, 50, 100, 250, 500, 1000`
- **Stability and residual analysis:** Pairwise Jaccard similarity and per-CpG selection frequency are measured across the 5 CV folds. When `--evaluate-test` is passed, the baseline and best configuration of each model family are evaluated once on the held-out test set, exporting per-sample predictions, age-group residual breakdowns, and final selected CpGs.

## Full GSE40279 results (470,043 candidate CpGs)

| Model | Best CpG count | Best params | Dev 5-fold CV MAE (years) | Held-out Test MAE (years) | Held-out RMSE (years) | Held-out R² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Mean age | 0 | - | 11.89 ± 0.39 | 11.99 | 14.98 | -0.000 |
| Random Forest | 50 | 200 trees | 4.43 ± 0.12 | 4.32 | 5.32 | 0.874 |
| **Elastic Net** | **1000** | `alpha=1.0, l1_ratio=0.1` | **3.61 ± 0.12** | **3.27** | **4.13** | **0.924** |

- **Top age-correlated CpG (development set):** `cg16867657` (`ELOVL2`, Chr 6 `TSS1500`, Pearson `r = 0.855`), followed by `FHL2`, `TRIM59`, and `CCDC102B` (`358` CpGs with `|r| >= 0.5`).
- **Hannum (2013) biological overlap:** The final Elastic Net candidate set (`k=1000`) recovers `64/69` (`92.75%`) of the CpG markers from Hannum et al. (2013), and retains `61/69` (`88.41%`) with non-zero regression weights (out of 472 active CpGs).
- **CpG selection stability (5-fold CV):** Mean pairwise Jaccard similarity ranges from `0.65` (`k=50`) to `0.77` (`k=10`) and `0.74` (`k=1000`, with 731/1000 core CpGs selected in all 5 folds).
- **Summary tables & overview:** [CV and held-out test metrics](docs/tables/gse40279_cv_and_test_metrics.csv), [CpG selection stability](docs/tables/gse40279_cpg_stability.csv), [age-group residual breakdown](docs/tables/gse40279_age_group_residuals.csv), [top annotated CpGs](docs/tables/gse40279_top_annotated_cpgs.csv), [Hannum 2013 overlap](docs/tables/gse40279_hannum_overlap.csv), and [Turkish project overview (team split)](docs/project-overview-tr.md).

### Key figures

![Development 5-Fold CV Error vs. Number of Selected CpG Sites](docs/figures/02_mae_vs_cpg_count.png)

![Held-Out Test Set: Predicted vs. Chronological Age](docs/figures/04_predicted_vs_actual_age.png)

![CpG Feature Selection Stability Across 5-Fold Cross-Validation](docs/figures/03_cpg_selection_stability.png)

![Residual Analysis Across Age Brackets](docs/figures/05_residuals_by_age_group.png)

![Chronological Age Distribution](docs/figures/01_age_distribution.png)

## Repository layout

```text
.
|-- .gitattributes
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- download_gse40279.py
|-- dataset_io.py
|-- prepare_gse40279.py
|-- eda.py
|-- train.py
|-- annotate_cpgs.py
|-- plot_results.py
|-- run_full_pipeline.py
|-- tests/
|   `-- test_pipeline.py
|-- data/
|   `-- README.md
`-- docs/
    |-- project-proposal.md
    |-- project-overview-tr.md
    |-- figures/
    `-- tables/
```

## Verification tests

```powershell
.venv\Scripts\python.exe -m pip install pytest
.venv\Scripts\python.exe -m pytest -v tests/test_pipeline.py
```

## Data and generated files

See [the data notes](data/README.md) for the verified dataset source and local storage layout. Dataset downloads, participant-level metadata, processed data, trained models, environments, caches, and generated experiment outputs are excluded by `.gitignore`.

## References

- Hannum et al. (2013), [Genome-wide methylation profiles reveal quantitative views of human aging rates](https://doi.org/10.1016/j.molcel.2012.10.016).
- NCBI GEO, [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279).
- scikit-learn, [Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html) and [preventing data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
