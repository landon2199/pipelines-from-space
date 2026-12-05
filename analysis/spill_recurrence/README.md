# Spill recurrence

A side analysis of Texas pipeline spills, run Nov 14 to 15, 2026 by Landon Melesky for GEOG 392 Group 10. It uses the
PHMSA spill reports only (no satellite data, no NDVI). Two questions:

- **Part A:** for each spill, can the report's details tell a corrosion spill from other causes?
- **Part B:** do places that spilled in 2010 to 2018 spill again in 2019 to 2026, more than the miles of pipe there would
  explain?

A Knox test also asks whether spills cluster in both space and time. Every result is **an association, not a cause.**

## What's here

| Folder | What |
|---|---|
| `notebooks/` | 8 Jupyter notebooks, run in order, saved with their outputs. Conda env `geog392-geoai` (`environment-geog392-geoai.yml` at the repo root) runs them; see "Which environment made the saved outputs" below. |
| `figures/` | 28 PNGs. The number at the start of each name is the notebook that made it. |
| `results/` | 30 CSV tables written by the notebooks, numbered the same way. |

| Notebook | Pipe type | What it does | Run time |
|---|---|---|---|
| `01_explore_spills` | Liquid | Explore the data: missing values, histograms, correlation, pairs plot, map | seconds |
| `02_corrosion_model` | Liquid | Part A: logistic regression, naive Bayes, KNN, random forest; grouped k-fold, permutation importance, VIF | about 13 min |
| `03_knox_test` | Liquid | Knox space-time test, plus a version that shuffles dates only within each ecoregion | about 1 min |
| `04_recurrence_forecast` | Liquid | Part B: score each 1 km piece of pipe; hit rate and PAI in the top 1, 5 and 10% of pipe km | about 2 min |
| `05_explore_gas` | Gas | Explore the gas transmission and gathering data | seconds |
| `06_gas_corrosion_model` | Gas | Part A for gas | about 11 min |
| `06b_gas_knox_test` | Gas | Knox test for gas, plus a same-operator version | seconds |
| `07_gas_recurrence_forecast` | Gas | Part B for gas, plus in-service and transmission-only checks | about 11 min |

Notebooks 03 and 06b read the event tables that 02 and 06 write (`results/02_events.csv`, `results/06_events.csv`).

## Which numbers are checked

Fresh reviewers rechecked the numbers from notebooks 02 to 07 against these tables (Nov 14, 15 and 17, 2026). **The
exploration notebooks (01 and 05) were not rechecked against a table**, so treat them as a first look.

## Which environment made the saved outputs

Checked Nov 28, 2026. The saved notebooks record Python 3.12.16, and their kernel name is `python3`, which on the
author's PC points to a different conda env (Python 3.12.16, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1), not to
`geog392-geoai` (Python 3.12.15, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1). Rerun with that `python3` kernel, all
30 tables and 28 figures here came out identical (tables equal value for value, figures byte for byte). Rerun in
`geog392-geoai`, notebook 04 differs slightly: cross-validated ROC area within 0.001 (`04_cv_training.csv`), PAI and
its interval within 0.1% (`04_forecast_metrics.csv`), km shares within 4e-6 (`04_rolling_by_year.csv`); notebook 03
is identical. No conclusion changes. To run them, pick the kernel on purpose (for example
`jupyter nbconvert --execute --ExecutePreprocessor.kernel_name=<kernel>`), because `python3` means whatever that name
points to on your computer.

## Running the notebooks

Open them from anywhere inside this repository: the first cell finds the repository by looking upward for
`common/config.py`, and then uses the project folder that `common.config` points at (see "Running the analysis" in the repository README). Figures and tables are written to `figures/` and `results/` in this folder,
so a rerun overwrites them and `git diff` shows what changed.

Inputs, all inside the project folder (not in this repository):

| Input | Path in the project folder | Source |
|---|---|---|
| PHMSA hazardous liquid accidents, Jan 2010 on | `data/phmsa/accident_hazardous_liquid_jan2010_present.txt` | PHMSA distribution, transmission and gathering, LNG, and liquid accident and incident data |
| PHMSA gas transmission and gathering incidents, Jan 2010 on | `data/phmsa/incident_gas_transmission_gathering_jan2010_present/` | the same PHMSA page |
| EPA Level III ecoregions of Texas | `data/statewide/ecoregions_epa_l3_texas.gpkg` | US EPA |
| Spills on the right of way | `data/statewide/spills_right_of_way_since_2010.gpkg` | made by `spills/` |
| The project's 172 spill events | `outputs/agent/spill_events.parquet` | made by `analysis/agent_tables.py` |

`RAW_INPUTS.md` at the repository root says where each raw file was downloaded and when.

**Notebooks 04 and 07 also need the v3 pipeline zones** (layer `segments` of the per-ecoregion GeoPackages, about
8.9 GB). They are not stored here or in the shared Drive. The notebooks read them from the folder named by the
environment variable `GEOG392_ZONES_V3`, or from `~/.geog392/zones_v3` if it is not set, the same rule as
`zones/build_zones.py`. To make them, run `zones/build_zones.py --version v3` (RUN_ORDER.md, step 2.1, with the
Railroad Commission statewide pipelines from `prep/`). Both notebooks stop if less than 10 to 12 GB of memory is free
(the check runs on Windows only). Their saved outputs, figures and tables are here either way.
