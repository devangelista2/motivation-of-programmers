# Motivation of Programmers

This repository contains the replication code and generated artifacts for the paper **"An empirical analysis of the motivation of programmers"**.

The study was published with the following co-authors:

- Davide Evangelista
- Simone Giannone
- Zamira Kholmatova
- Andrei Mikriukov
- Mariia Snigireva
- Giancarlo Succi
- Alexander Tormasov

## Repository Contents

- `replicate_tables.py`: main script to reproduce numerical analyses and tables.
- `replicate_plots.py`: script to regenerate paper figures.
- `src/`: analysis modules split by research question (`RQ1.py`, `RQ2.py`, `RQ3.py`) plus preprocessing and constants.
- `data/questionnaire_response.xlsx`: input dataset used for replication.
- `outputs/`: generated CSV/TXT/PDF/PNG artifacts.

## Environment Setup (uv)

This project is configured for `uv`-based reproducibility.

1. Install `uv` (if not already installed).
2. From the repository root, run:

```bash
uv sync
```

This command creates `.venv/` and installs the exact dependency set from `uv.lock`.

If you need to refresh the lockfile after dependency changes:

```bash
uv lock
uv sync
```

## Data Assumptions

The replication scripts expect the questionnaire spreadsheet at:

`data/questionnaire_response.xlsx`

Important:

- The code matches questionnaire columns by exact header text.
- WEIMS item columns and `Do you enjoy your job?` must be present.
- Demographic summaries are produced only if the expected demographic columns exist.

## Reproduce Tables and Statistical Outputs

Run:

```bash
uv run python replicate_tables.py --xlsx data/questionnaire_response.xlsx --save_csv
```

Optional flag:

- `--run_icc`: also compute ICC(1,k) per WEIMS subscale.

Example:

```bash
uv run python replicate_tables.py --xlsx data/questionnaire_response.xlsx --save_csv --run_icc
```

This script performs:

- Data loading and coercion of questionnaire numeric fields.
- Completeness filtering on all WEIMS items.
- RQ1 descriptive and distribution-shape tables.
- RQ2 derived indices: `W-SDI`, `W-SDM`, `W-NSDM`.
- RQ3 median split, correlation matrices, reliability analysis, and regression.
- Regression diagnostics: VIF, heteroskedasticity tests, residual plots.
- Robustness checks: HC3-robust OLS and ordinal-logit sensitivity analysis.
- Construct validity checks: KMO, Bartlett test, and exploratory factor analysis.
- Export of replication artifacts to `outputs/`.

## Reproduce Figures

Run:

```bash
uv run python replicate_plots.py
```

Generated figure files:

- `demographics_3panel.pdf`
- `demographics_3panel.png`
- `correlation_heatmap.pdf`
- `correlation_heatmap.png`

## Expected Output Files

When running `replicate_tables.py` with `--save_csv`, the script writes:

- `outputs/table_I_descriptives.csv`
- `outputs/table_II_shape.csv`
- `outputs/indices.csv`
- `outputs/rq3_median_split.csv`
- `outputs/table_IV_correlations_r.csv`
- `outputs/table_IV_correlations_p.csv`
- `outputs/reliability_cronbach_alpha.csv`
- `outputs/avg_interitem_correlation.csv`
- `outputs/regression_job_enjoyment_coefficients.csv`
- `outputs/regression_job_enjoyment_summary.txt`
- `outputs/regression_job_enjoyment_vif.csv`
- `outputs/regression_job_enjoyment_heteroskedasticity.csv`
- `outputs/regression_job_enjoyment_hc3_coefficients.csv`
- `outputs/regression_job_enjoyment_ordinal_logit_summary.txt`
- `outputs/regression_job_enjoyment_ordinal_logit_coefficients.csv`
- `outputs/regression_job_enjoyment_diagnostics.pdf`
- `outputs/regression_job_enjoyment_diagnostics.png`
- `outputs/kmo_overall.csv`
- `outputs/kmo_items.csv`
- `outputs/bartlett_test.csv`
- `outputs/efa_loadings.csv`
- `outputs/efa_eigenvalues.csv`
- `outputs/demographics_gender_pct.csv` (if demographic column exists)
- `outputs/demographics_current_location_pct.csv` (if demographic column exists)
- `outputs/demographics_birthyear_bins_pct.csv` (if demographic column exists)
- `outputs/icc_1k.csv` (only with `--run_icc`)

## Citation
TBD
