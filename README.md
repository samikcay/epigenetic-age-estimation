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

## Live interactive demos

Two zero-dependency local web demos (built on Python's standard `http.server`, using models fitted strictly on the 524-sample development split) are included:

### 1. DNA Age Clock (Simplified presentation demo, `http://127.0.0.1:8050`)

```powershell
.venv\Scripts\python.exe export_demo_bundle.py
.venv\Scripts\python.exe demo_app.py
```

- **1. Try a Real Person:** Pick any of the 132 locked test individuals (or drop a 1-row CpG CSV from `outputs/demo_bundle/sample_uploads/`) to compare Real Age vs. DNA Predicted Age on a visual timeline, inspect the Top 5 DNA Clues (*ELOVL2*, *FHL2*, *TRIM59*, etc.), and compare all 4 core models.
- **2. DNA Age Slider:** Move a single coordinated aging slider or 4 key aging gene sliders to watch predicted DNA age respond in real time.
- **3. Model Results:** Review the summary accuracy table and all 7 evaluation plots.

### 2. Epigenetic Age Explorer (Multi-`k` panel explorer, `http://127.0.0.1:8765`)

See [demo notes (TR)](demo/README.md) for presentation usage and instant `k ∈ {10, 50, 100, 500, 1000, 5000}` switching:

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

### Baseline comparison (`k = 10..1000`)

| Model | Best CpG count | Best params | Dev 5-fold CV MAE (years) | Held-out Test MAE (years) | Held-out RMSE (years) | Held-out R² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Mean age | 0 | - | 11.89 ± 0.39 | 11.99 | 14.98 | -0.000 |
| Random Forest | 50 | 200 trees | 4.43 ± 0.12 | 4.32 | 5.32 | 0.874 |
| **Elastic Net (Base)** | **1000** | `alpha=1.0, l1_ratio=0.1` | **3.61 ± 0.12** | **3.27** | **4.13** | **0.924** |

### Extended model comparison (`k = 10..5000`, bootstrap 95% CIs)

| Model | Best CpG count | Dev 5-fold CV MAE (years) | Held-out Test MAE (95% CI) | Held-out RMSE (years) | Held-out R² | Paired Wilcoxon vs. Elastic Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean age | 0 | 11.89 ± 0.39 | 11.99 (10.55–13.65) | 14.98 | -0.000 | `p < 0.0001` |
| Random Forest | 50 | 4.43 ± 0.12 | 4.32 (3.81–4.86) | 5.32 | 0.874 | `p < 0.0001` |
| Gradient Boosting | 500 | 4.12 ± 0.11 | 4.27 (3.81–4.77) | 5.12 | 0.883 | `p < 0.0001` |
| SVR | 500 | 4.08 ± 0.29 | 3.64 (3.18–4.14) | 4.60 | 0.906 | `p = 0.0005` |
| **Elastic Net (Extended)** | **5000** | **3.32 ± 0.14** | **2.86 (2.50–3.21)** | **3.53** | **0.945** | Reference |

- **Top age-correlated CpG (development set):** `cg16867657` (`ELOVL2`, Chr 6 `TSS1500`, Pearson `r = 0.855`), followed by `FHL2`, `TRIM59`, and `CCDC102B` (`358` CpGs with `|r| >= 0.5`).
- **Hannum (2013) biological overlap:** At `k=1000`, Elastic Net recovers `64/69` (`92.75%`) of the published Hannum CpG markers (`61/69` non-zero). At `k=5000`, Elastic Net recovers `68/69` (`98.55%`) and retains `65/69` (`94.20%`) with non-zero weights (out of 2,506 active CpGs).
- **CpG selection stability (5-fold CV):** Mean pairwise Jaccard similarity stays between `0.65` (`k=50`) and `0.77` (`k=10`), reaching `0.74` at `k=1000`–`2000` and `0.69` at `k=5000` (`3,363/5,000` core CpGs selected in all 5 folds).
- **Sex & ethnicity subgroup analysis:** Across all 656 samples (out-of-fold + held-out Elastic Net), Hispanic - Mexican participants show statistically significantly lower epigenetic age acceleration (`-0.84` vs. `+0.45` years in Caucasian - European, `p = 0.0001`; same direction on the 132-sample hold-out set, `p = 0.34`). Sex differences show a slight directional trend toward higher acceleration in males (`+0.15` vs. `-0.14` years) that is not statistically significant (`p = 0.40` combined, `p = 0.95` test).
- **Summary tables & overview:**
  - Baseline: [CV & test metrics](docs/tables/gse40279_cv_and_test_metrics.csv), [CpG stability](docs/tables/gse40279_cpg_stability.csv), [age-group residuals](docs/tables/gse40279_age_group_residuals.csv), [top annotated CpGs](docs/tables/gse40279_top_annotated_cpgs.csv), [Hannum overlap](docs/tables/gse40279_hannum_overlap.csv)
  - Extended: [extended metrics](docs/extended_tables/gse40279_extended_cv_and_test_metrics.csv), [bootstrap CIs](docs/extended_tables/gse40279_bootstrap_test_metrics.csv), [paired Wilcoxon tests](docs/extended_tables/gse40279_paired_model_comparison.csv), [sex/ethnicity subgroups](docs/extended_tables/gse40279_subgroup_errors.csv), [extended Hannum overlap](docs/extended_tables/gse40279_extended_hannum_overlap.csv)
  - Team report: [Turkish project overview (team split)](docs/project-overview-tr.md)

### Key figures

![Development 5-Fold CV Error vs. Number of Selected CpG Sites](docs/extended_figures/02_mae_vs_cpg_count.png)

![Held-Out Test Set: Predicted vs. Chronological Age](docs/extended_figures/04_predicted_vs_actual_age.png)

![Bootstrap Test MAE Confidence Intervals](docs/extended_figures/06_bootstrap_test_mae_ci.png)

![CpG Feature Selection Stability Across 5-Fold Cross-Validation](docs/extended_figures/03_cpg_selection_stability.png)

![Residual Analysis Across Age Brackets](docs/extended_figures/05_residuals_by_age_group.png)

![Epigenetic Age Acceleration by Sex and Ethnicity](docs/extended_figures/07_age_acceleration_by_subgroup.png)

![Chronological Age Distribution](docs/extended_figures/01_age_distribution.png)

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
|-- extract_metadata.py
|-- eda.py
|-- train.py
|-- annotate_cpgs.py
|-- statistical_analysis.py
|-- plot_results.py
|-- run_full_pipeline.py
|-- export_demo_bundle.py
|-- demo_app.py
|-- demo_ui/
|   |-- index.html
|   |-- styles.css
|   `-- app.js
|-- demo/
|   |-- README.md
|   |-- app.py
|   |-- build_demo_bundle.py
|   `-- index.html
|-- Epigenetic_Age_Estimation_Presentation.pptx
|-- tests/
|   `-- test_pipeline.py
|-- data/
|   `-- README.md
`-- docs/
    |-- project-proposal.md
    |-- project-overview-tr.md
    |-- figures/
    |-- tables/
    |-- extended_figures/
    `-- extended_tables/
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
