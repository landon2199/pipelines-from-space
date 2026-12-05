# Run order: from raw downloads to every current result

> **How to read this file.** It is the development run record. Names such as FIX_PLAN, ACCURACY_BATCH.md,
> REPRO_BATCH.md and EE_RUNS.md are working documents that are not in this repository, and so is the `docs/` folder.
> Commands are written for Windows with the repository folder placed inside the project folder, so `..\outputs` and
> `..\data` mean the project folder's `outputs` and `data`; adjust those paths if your copy is elsewhere.

Written Nov 9, 2026 (FIX_PLAN item 3.6).

**There is no single run-all script yet.** This order was written from the code (imports, docstrings and `--help` text) and from the run logs and manifests in `outputs\results\`. It was then checked step by step (next paragraph). Where a step's inputs or timing are not written down, this file says "not confirmed".

**Checked on a clean slate, Nov 28, 2026.** Every step except stage 3 (the Earth Engine exports, about 5,800 EECU-hours in October against a quota of 1,000 a month) was rerun from this repository in empty sandbox project folders holding only the raw inputs and the saved exports, and every output was compared with the saved results. The work was split in four parts (stages 1-2; stage 4A and 4C; the spill tests of 4B; stage 5 and the Nov 18-24 analyses); within each part every step read the rebuilt output of the steps before it, and each part read the saved copies of the earlier parts, which themselves rebuilt exactly. Each row below says what matched and explains every difference.

Read these notes first.

- **Who runs what.** Stage 1 (prep) and stage 2 (zones) run on any PC with the repo. Stage 3 (extract) needs an Earth Engine account and a Google Drive folder. **Those jobs were run once, in October.** Their outputs are in `outputs\geog392_zone_stats\` and the job log is `extract\jobs_log.csv` (1,211 jobs, Oct 7-18). Do not rerun them to reproduce a result. Everything from stage 4 on reads those saved files.
- **Not in the repository.** `extract\jobs_log.csv`, the project folder's `outputs\` and the `docs\` folder (the team's handouts and decks). The map data builder that used to live in `docs\handout.py --map-data` is now `publish\map_data.py` (step 5.1).
- **Where to run.** Every command runs from the repo root. Scripts that take no path arguments find the project folder themselves through `common/config.py` (the `GEOG392_PROJECT` variable, then `~\.geog392\project_folder.txt`, then the folder that holds the repository).
- **Python.** The commands were run in a Python 3.14.7 virtual environment with the versions in `requirements-lock.txt` (numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1). The H5 steps match the frozen hashes only with these versions.
- **Times.** Only a few steps have a time in a log or note. The others say "not confirmed".
- **Raw inputs.** Where each raw file came from, with checksums, is in `RAW_INPUTS.md`.

## WARNING: a stale cache is rebuilt silently

`every_pipeline_record.load()` (in `analysis/every_pipeline_record.py`) reuses `outputs\results\every_pipeline_record\segment_spring.parquet` only while it is "fresh". Fresh means its JSON tag matches the pixel rule (`matched pixels >= 20 (D50)`) and the file is newer than the newest `wall_*_wall_20XX.csv` export. If either test fails, `load()` **rebuilds the table and overwrites it with no warning.** That would replace the table behind the D50 headline.

Any script that calls `load()` can trigger it. `weather_adjusted_trend.py` does (ACCURACY_BATCH.md line 106, finding W-2.1b). Before a rerun:

1. Do not touch, copy or re-save any `wall_*.csv` in `outputs\geog392_zone_stats\` (a newer file time makes the cache stale).
2. Copy `segment_spring.parquet` and `segment_spring.json` somewhere safe first.
3. After the run, check the parquet's date. If it changed and you did not mean it to, restore the copy.

## Stage 1. Prep: statewide pipelines

| Step | Command | Reads | Writes | Time |
|---|---|---|---|---|
| 1.1 Download the RRC county zips | `python prep\download_rrc_pipelines.py <download folder>` | RRC's "Pipeline Layers by County" page (link in the script, `LINK` and `ACTION`) | one `pipeline<FIPS>.zip` per county, plus a manifest with size and SHA-256 | Oct 6 run: 9 min, 255 files, 193.4 MB (22:28 to 22:37 UTC, `data\statewide\SOURCES.md`). Nov 28: 9.5 min, 194.0 MB; RRC rewrites every zip, so the hashes always differ |
| 1.2 Merge into one file | `python prep\build_statewide_pipelines.py <download folder> ..\data\statewide\pipelines_texas_rrc_20261006.gpkg` | the zips | `data\statewide\pipelines_texas_rrc_20261006.gpkg` (497,884 lines, layer `pipelines`), `..._manifest.csv`, `..._summary.csv` | under 45 s. **A new download does not give the Oct 6 file:** on Nov 28, 239 of 255 counties had changed (494,027 lines; 21,653 Oct 6 lines, 4.35%, gone by exact geometry, 16,887 new, 24,541 with changed attributes). Today's script also adds a `near_dup_geometry` column. So the saved Oct 6 GeoPackage (checksum in `RAW_INPUTS.md`) is the recorded raw input for everything after this step |
| 1.3 Ecoregions | `python zones\get_ecoregions.py ..\data\statewide\ecoregions_epa_l3_texas.gpkg` | Earth Engine asset `EPA/Ecoregions/2013/L3` (needs an Earth Engine sign-in) | `data\statewide\ecoregions_epa_l3_texas.gpkg` | 140 s. Checked Nov 28: identical except the `source` date text |
| 1.4 Spill list (PHMSA) | Download the PHMSA zip by hand (the site blocks scripts), then `python spills\phmsa_texas.py`, then `python spills\spills_since_2010.py` | `data\phmsa\accident_hazardous_liquid_jan2010_present.txt`; the RRC lines | `outputs\phmsa_texas_accidents.gpkg` (in the repo's own `outputs\`), `data\statewide\spills_right_of_way_since_2010.gpkg` | 12.5 s and 1.4 s. Checked Nov 28: the spill list is identical (175 spills). The saved accidents GeoPackage was made with `--gdb` on last year's GEOG 391 geodatabase, before the NADCON5 grids were installed; that reproduces it exactly. The default command gives the same accidents but different `m_to_line` and `nearest_line_commodity`, which nothing reads (see `RAW_INPUTS.md`) |

## Stage 2. Zones: segments, rings, sample, spill sites

Zones are the 1 km segments and the rings beside them. They are made once, on the local disk. Everything here is v2 (the Oct 7 zones that the census and the sample use). The v3 zones (`build_zones.py --version v3`) are used only by spill recurrence notebooks 04 and 07; no Earth Engine result uses them (184 of their 252 uploads failed on Nov 1).

| Step | Command | Reads | Writes | Time |
|---|---|---|---|---|
| 2.1 Build zones, one ecoregion at a time | `python zones\build_zones.py --lines ..\data\statewide\pipelines_texas_rrc_20261006.gpkg --ecoregions ..\data\statewide\ecoregions_epa_l3_texas.gpkg --out ..\outputs\zones\statewide` | steps 1.2 and 1.3 | `outputs\zones\statewide\<nn>_<ecoregion>.gpkg` (layers `segments`, `rings`), `ee_upload\<region>_rings.csv`, coverage tables, `build_statewide.json` | Checked Nov 28: all 11 ecoregions identical (rows, values, geometry) and every `ee_upload` CSV byte-identical, so `zone_id` and `segment_id` match the Earth Engine exports. Time per ecoregion (s): 24: 3,187; 25: 983; 26: 246; 27: 114; 29: 255; 30: 267; 31: 555; 32: 172; 33: 360; 34: 4,718; 35: 7,463 (about 5 h in all with 3 workers; peak about 8 GB per worker: run one ecoregion at a time on a 32 GB PC). `coverage_statewide.csv` matches once its two short-piece reasons are merged (older code split them). A stopped run resumes (finished ecoregions are skipped). |
| 2.2 Draw the sample (3,499 segments) | `python zones\draw_sample.py --zones ..\outputs\zones\statewide --out ..\outputs\zones\sample_v1` | 2.1 | `sample_segments.csv`, `sample.gpkg`, `ee_upload\<name>_rings.csv`, `SAMPLE.md` in `outputs\zones\sample_v1`. Seed is fixed. | 12 s. Checked Nov 28: identical with the defaults (`--size 3500`) |
| 2.3 Ten 50 m bands for the sample | `python zones\sample_bands.py --sample ..\outputs\zones\sample_v1 --lines ..\data\statewide\pipelines_texas_rrc_20261006.gpkg --name sample_v1_b50` | 2.2 | layer `rings_b50` in `sample.gpkg`, `cleaning_b50.csv`, `ee_upload\sample_v1_b50_rings.csv` | 208 s. Checked Nov 28: identical |
| 2.4 Coverage supplement (dense areas and short pieces) | `python zones\draw_supplement.py --zones ..\outputs\zones\statewide --lines ..\data\statewide\pipelines_texas_rrc_20261006.gpkg` (the defaults `--dense 1000 --short 1500` are what ran) | 2.1 | `outputs\zones\sample_v2_supplement\` | 11 min, about 9 GB. Checked Nov 28: identical |
| 2.5 Census zones (band plus comparison ring only) | `python zones\wall_zones.py --zones ..\outputs\zones\statewide` | 2.1 (`ee_upload\<region>_rings.csv`) | `outputs\zones\statewide\ee_upload_wall\` (11 tables) | 27 s. Checked Nov 28: all 11 byte-identical |
| 2.6 Spill sites and their comparison spots | `python zones\spill_zones.py --spills ..\data\statewide\spills_right_of_way_since_2010.gpkg --lines ..\data\statewide\pipelines_texas_rrc_20261006.gpkg --ecoregions ..\data\statewide\ecoregions_epa_l3_texas.gpkg --out <spills .gpkg>`, then `zones\spill_rematch.py --old <spills .gpkg> --lines ... --ecoregions ... [--pool 50]` | 1.2, 1.3, 1.4 | spill zones and the re-matched spills on corrected lines (D48 "v2") | 85 s and 42 s, then 46 s and 30 s (default `--pool 50`). Checked Nov 28: identical, except the tag-m rematch CSVs: the saved ones are the Oct 11 first-pass upload, a superset with 876 and 656 more zones, because the script never overwrites an existing m file. No analysis is affected |
| 2.7 Land cover at each spill site | `python zones\site_landcover.py --natural` | 2.6 (and Earth Engine for the maps) | land cover share per site circle | 134 s (default) and 102 s (`--natural`), Earth Engine reads only. Checked Nov 28: byte-identical. `--dynamic-world` was not rerun |
| 2.8 Map years for the annual land cover | `python extract\before_years.py <asset name>` (for example `wall_24_chihuahuan_deserts`, `sample_v1_b50`, `spills_v1`) | the census strip dates (`every_pipeline_record\strips.csv`) | `outputs\zones\land_before\<asset>.csv` | only needed for the `annual_lc_*` exports, which no current result reads. Skip it to reproduce today's results. |

## Stage 3. Extract (Earth Engine): run once, in October

These need the project lead's Earth Engine account and the Drive folder `geog392_zone_stats`. They were run once. Do not rerun them to check a result. Earth Engine's compute quota is 1,000 EECU-hours a month (Contributor tier). `jobs_log.csv` adds to about 5,768 EECU-hours for October (EE_RUNS.md warning 2).

First upload each zone table to Earth Engine (`python zones\ee_upload.py <zones .csv with zone_id,WKT> <asset folder name>`), then run the extracts. The census and the spill exports used the land-cover rule NLCD 2021 (names without `annual_lc_`).

| Step | Command (as in the script's usage line) | Writes (to `outputs\geog392_zone_stats\`) |
|---|---|---|
| 3.1 Census, Sentinel-2 | `python extract\run_wall_to_wall.py --zones <asset folder> [<asset folder> ...] --springs 2018 ... 2026` | `wall_<nn>_<region>_wall_<year>.csv`, 2018-2026 |
| 3.2 Census, Landsat | `python extract\run_wall_to_wall.py --zones <asset folder> ... --sensor landsat --springs 2008 ... 2026` | `wall_<nn>_<region>_landsat_wall_<year>.csv`, 2008-2017 and 2026 |
| 3.3 Sample, image by image (Sentinel-2 20 m) | `python extract\run_springs.py --sample <asset folder> --spills <asset folder> --springs 2025 2024 ... [--budget 140]` | `sample_v1_b50_per_image_<year>*.csv`, `sample_v1_b50_and_spills_v1_*` (temperature, drought, fixed values), `spills_v1*_per_image_<year>_10m.csv`, `spills_v1*_fixed.csv` |
| 3.4 Sample in Landsat | `extract\run_landsat_spills.py` for the spills, and the sample's Landsat jobs (`sample_v1_landsat_per_image_<year>.csv`). The exact command for the sample's Landsat jobs is not confirmed. | `spills_2010*_landsat_per_image_<year>.csv`, `sample_v1_landsat_per_image_<year>.csv` |
| 3.5 Every clear image near each spill | `python extract\run_spill_series.py --spills <asset folder> [--only S024 S045] [--days 365]` | `spills_v1_series_S###.csv` |
| 3.6 Coverage supplement | not confirmed which script (it is `run_springs.py` or `run_part2.py` on the supplement assets) | `sample_v2_supp_per_image_*.csv` (about 2 GB; the raw input of `corridor_supplement_9springs`) |
| 3.7 Other extracts | `extract\man_made.py` (hard-surface check), `extract\emit_points.py --submit` then `--fetch` (EMIT spectra at spills), `extract\run_pixel_pilot.py` (finer pieces), `extract\run_naip_spills.py` (NAIP photos at spills; its tables are archived off Drive since Nov 9) | `sample_v1_pixels_*`, `sample_v1_comparison_composite_*`, `*_man_made*`, `embeddings_*`, `methane_m4_composite_*` |
| 3.8 Waiting and checking | `python extract\wait_for_exports.py <job-name prefix>` (add `--then python <script>` to start an analysis when the files have synced) | nothing new |

On Nov 9, 169 old exports were archived off Drive to `~/.geog392/ee_exports_archive\` (see `outputs\geog392_zone_stats\MOVED_OFF_DRIVE.txt`). No current result reads them.

## Stage 4. Analysis: from the saved exports to the current results

The order below follows what each script imports and reads. Steps with a "current result" tag feed a row in `outputs\results\README.md` under "Current results (Nov 7-9)". Run these from the repo root. Everything writes inside `..\outputs\results\`.

### 4A. Sample and census tables

**Checked Nov 28, 2026 on a clean slate** (a sandbox project folder holding only `data\`, the Earth Engine exports and
the zones; each step below read the rebuilt output of the steps before it, not a saved copy). Every step matches the
saved results except where a row says otherwise. The rows are in the order a clean slate must run them (4.2 and the
Landsat run before 4.1; 4.10 before 4.5). Times are wall clock on a busy PC.

| Step | Command | Reads | Writes | Time (Nov 28) |
|---|---|---|---|---|
| 4.2 Sample corridor test, ten 50 m bands | `python analysis\corridor.py --results ..\outputs\geog392_zone_stats --pattern "sample_v1_b50_per_image_*.csv" --sample ..\outputs\zones\sample_v1 --out ..\outputs\results\corridor_sample_v1_b50_9springs --indices NDVI NDMI SAVI MNDWI NDRE S2REP BSI`, then `python analysis\figure_profile.py --bands ..\outputs\results\corridor_sample_v1_b50_9springs --spring "all springs" --label "springs 2018-2026"` | the per-image exports (10 files; spring 2024 is two) and the sample weights | `segment_spring.csv` (1,999,095 rows), `statewide.csv`, `SUMMARY.md`, the profile figure | 47 min |
| 4.2b Four rings (`corridor_sample_v1_9springs_pooled`) | the same `corridor.py` command with `--out ..\outputs\results\corridor_sample_v1_9springs_pooled --pool "100-250=100-150,150-200,200-250" "250-500=250-300,300-350,350-400,400-450,450-500"`, then `python analysis\figure_corridor.py --results ..\outputs\results\corridor_sample_v1_9springs_pooled --index NDVI --label "springs 2018-2026"` (and `--index NDMI`) | as 4.2 | `segment_spring.csv` (851,291 rows), `statewide.csv`, `SUMMARY.md`, two figures | 21 min |
| 4.2c The sample in Landsat | `python analysis\corridor.py --results ..\outputs\geog392_zone_stats --pattern "sample_v1_landsat_per_image_*.csv" --sample ..\outputs\zones\sample_v1 --out ..\outputs\results\corridor_sample_v1_landsat_19springs --indices NDVI NDMI SAVI MNDWI BSI` | the sample's Landsat exports | `corridor_sample_v1_landsat_19springs\` (1,284,070 rows) | 23 min |
| 4.1 Data rules (D37) | `python analysis\data_rules.py` | `segment_spring.csv` of 4.2b and 4.2c, the `wall_*_wall_2026.csv` exports | `results\data_rules\` (strip dates, spill audit, 8 tables) | 18 s |
| 4.3 Landsat on the Sentinel-2 scale | `python analysis\landsat_scaling.py` | 4.2b, 4.2c | `results\landsat_scaling\` (`fit.csv`, `by_spring.csv`, `trend.csv`, 5 figures) | 4 min |
| 4.4 Map conversion (per-ecoregion Landsat-to-Sentinel-2 line) | `python analysis\map_conversion.py` | the census exports, spring 2026 in both sensors; 4.3 | `results\map_conversion\` | 37 s. One column, `median_landsat_on_s2_scale` in `by_region_spring.csv`, differs by up to 7.1e-6: the saved file was made on Oct 11 with the Oct 11 Landsat line, before `fit.csv` was rewritten on Oct 12. Nothing later reads it |
| 4.10 **Trend checks** (current result: `trend_checks\`) | `python analysis\trend_checks.py` | sample Landsat and Sentinel-2 exports, 4.3 (not 4.5) | `results\trend_checks\` (10 tables, 2 figures) | 61 s |
| 4.5 **Every pipeline (the census)** (current result: `every_pipeline_record\SUMMARY.md`) | `python analysis\every_pipeline_record.py` | all `wall_*_wall_20XX.csv` and `wall_*_landsat_wall_20XX.csv`, the zones' `segments` layers, 4.1, 4.3 (`fit.csv`, read when the module is imported, and `by_spring.csv`), 4.4, 4.10 (`checks_c_ecoregions.csv`) | `every_pipeline_record\`: `segment_spring.parquet` (+ `.json` tag), `strips.csv`, `by_spring.csv`, `by_ecoregion_spring.csv`, `by_ecoregion.csv`, `trends.csv`, `figure_record.png`, `SUMMARY.md`; `headline_D50\sharing.csv` | 8 min, 3.2 GB. On the clean slate `load()` built the table fresh: 296,191 rows, the same SHA-256 as the saved file. See the stale-cache warning above |
| 4.6 **Headline H1, D50** (current result: `headline_D50\SUMMARY.md`) | `python analysis\ecoregion_bootstrap.py --corridor` (default 2,000 draws per resampling, as the saved headline used) | 4.5 and the statewide zones (for the sharing table) | `every_pipeline_record\headline_D50\`: `sharing.csv`, `correlogram.csv`, `headline.csv`, `SUMMARY.md`, `MANIFEST.csv` | 1.8 min. 1.76% [1.61, 1.94] on 292,989 segments, all files exact. With `--draws 4000` the estimate is the same and the interval [1.60, 1.95] (Monte Carlo: only the interval ends move) |
| 4.7 Ecoregion comparison (by ecoregion, 55 pairs) | `python analysis\ecoregion_bootstrap.py` (default 4,000 draws) | 4.5 | `every_pipeline_record\ecoregion_bootstrap\` | 2 min |
| 4.8a The sample half of the robustness table | `python analysis\corridor.py --compare-statistics --results ..\outputs\geog392_zone_stats --pattern "sample_v1_b50_per_image_*.csv" --sample ..\outputs\zones\sample_v1 --out ..\outputs\results\statistics_comparison --boot 200` | as 4.2 | `statistics_comparison\sample.csv` (448 rows) | 5 min. Only `--boot 200` reproduces the saved file (the default 500 does not) |
| 4.8 **Is the headline robust?** (current result: `statistics_comparison\SUMMARY.md`) | `python analysis\every_pipeline_record.py --compare-statistics` | 4.5, 4.7, 4.8a | `results\statistics_comparison\` | 75 min |
| 4.9 Vulnerability (SVI) | `python analysis\every_pipeline_record.py --vulnerability` | 4.5, 4.7, `data\svi\Texas.csv`, `data\svi\tl_2022_48_tract.zip` | `results\vulnerability\` | 56 min |
| 4.11 Weather-adjusted trend | `python analysis\weather_adjusted_trend.py` | 4.5 (through `load()`: **stale-cache warning**), the drought tables | `results\weather_adjusted_trend\` | 8 s. **The saved folder is from Oct 12, before the D50 census table, so it is out of date**; the rebuild equals the Nov 7 rerun in `fixes_2026-11-07\2.1_weather_trend\`, which holds the current numbers |

### 4B. Spills: events, H2, H3

The spill steps need the spill zones and exports from stages 2.6 and 3.3 to 3.5. **Spill events (D50 a) are made inside these scripts**: `events_table()` in `analysis/spills.py` writes `results\spill_events\` the first time a spill script runs. There is no separate command (current result: `spill_events\SUMMARY.md`).

| Step | Command | Reads | Writes |
|---|---|---|---|
| 4.12 **H2, Sentinel-2** (current result: `h2_sentinel2_v2\`) | `python analysis\spills.py --h2` (default `--out` is `..\outputs\results\h2_sentinel2_v2`) | `spills_v1*_per_image_<year>_10m.csv`, fixed values, spill zones, `spill_events` | `h2_sentinel2_v2\` (`effects.csv`, `h2_tests.csv`, `placebos.csv`, `SUMMARY.md`, ...); also `results\spill_events\` on the first spill run. Checked Nov 28 (clean slate): 74 s, every file byte-identical |
| 4.13 **H2, Landsat** (current result: `h2_landsat_v2\`) | `python analysis\spills_landsat.py --h2` | `spills_2010*_landsat_per_image_<year>.csv` | `h2_landsat_v2\`. Checked Nov 28: 135 s, byte-identical |
| 4.14 **H2 combined** (current result: `h2_SUMMARY.md`) | written by `h2_combined()` at the end of 4.12 and 4.13 (the `h2_combined()` call ending `h2()` in `spills.py` and `main()` in `spills_landsat.py`). `h2_combined()` writes it only when both sensors' `h2_tests.csv` exist, so on a clean slate the second H2 run writes it (checked Nov 28). `h3_v2_SUMMARY.md` follows the same rule. | both sensors' H2 folders | `results\h2_SUMMARY.md` |
| 4.15 **H3, Sentinel-2 and Landsat** (current result: `h3_v2_SUMMARY.md`) | `python analysis\spills.py --h3 --natural` and `python analysis\spills_landsat.py --h3 --natural` | same as 4.12 and 4.13 | `spills_9springs_rings_v2\`, `spills_landsat_2010_rings_v2\`, `h3_v2_SUMMARY.md`. Checked Nov 28 (98 s and 189 s): tests and summaries byte-identical. Each ring's `effects.csv` differs only in the descriptive column `commodity_group` (12 rows in Sentinel-2, 35 in Landsat): the saved H3 folders are from Oct 21, before the Nov 7 product correction, and were not rerun. No H3 test reads that column |
| 4.16 **H2, lenient check** (current result: `h2_lenient_2026-11-09\`) | `python analysis\lenient_h2.py` (`--report` to report from the saved work tables; `--sensor Landsat` for one sensor) | as 4.12 and 4.13, loosened rules (`FREEZE_2026-11-09.md`) | `h2_lenient_2026-11-09\`. Checked Nov 28 (18 min): every computed file byte-identical, including the 43 work tables. The saved `SUMMARY.md` has sections added by hand on Nov 9, and `MANIFEST.csv` was not written by the script |
| 4.17 **H4, spill size** (current result: `h4\RESULTS_H4.md`) | The frozen results in `results\h4\` come from exploration code that exists only in `run_log_H4.txt`. The rebuilt script reproduces them byte for byte: `python analysis\h4_spill_size.py --out <new folder>` (it refuses to write into `results\h4`; `results\h4\` holds the corrected run of Nov 7 21:42 (RESULTS_H4.md, 'Correction, Nov 7'); the 3.1 rebuild folder `results\fixes_2026-11-07\3.1_h4_h5_rebuild\h4\` predates that correction, so two of its tables differ on purpose. Checked Nov 28: 25 s, byte-identical with `results\h4\`) | the spill tables and photo labels | the five H4 CSVs plus a provenance block |
| 4.18 **H5, which segments spill next** (current result: `h5\RESULTS_H5.md`) | `analysis\h5_stage1_population.py --out <folder>` (63 s), then `analysis\h5_stage1_models.py --out <folder>` (122 s), then `analysis\h5_stage2_test.py --out <folder> [--continue-on-hash-difference]` (6 min 46 s). Use `python` for each. Times are from the rerun in REPRO_BATCH.md; on Nov 28 (clean slate, a busy PC) 197, 266 and 784 s, every output byte-identical and the hash gate passed. | `outputs\phmsa_texas_accidents.gpkg` (in the repository folder, not in Git: make it first with `python spills\phmsa_texas.py`; the rebuilt file gives byte-identical stage 1 output), the zones, 4.5, `FREEZE_H5.md` (read from `results\h5\`, or from the identical `audit\freeze\FREEZE_H5.md` when that folder is absent) | `h5_population.parquet`, `h5_scores_*.parquet`, `h5_results.csv`, ... In the rerun folder `results\fixes_2026-11-07\3.1_h4_h5_rebuild\h5\`. Stage 2 reads the 2023 and later spill labels, so a rerun is a replay, not a fresh test. |

H4 and H5 also contain exploration steps (Blocks 0, 1, 2 and 4a of the logs) that are not rebuilt. Not confirmed whether any frozen number depends on them (REPRO_BATCH.md, new warning 1).

### 4C. Other current results

| Folder | How it is made | Notes |
|---|---|---|
| `models_2026-11\` | `analysis\trend_sensor_break.py`, `analysis\drivers_vif.py`, `analysis\landcover_match_example.py`. Each runs as `python analysis\<name>.py` and writes beside the copy kept in its results folder (`models_2026-11\<name>\`; `landcover_match_example.py` writes to `models_2026-11\slide3_landcover_match\`). Checked Nov 28 on a clean slate: all tables and figures identical (4 to 10 s each). | **These five scripts have originals beside their results:** `analysis\data_look.py`, `analysis\lenient_h2.py`, `analysis\drivers_vif.py`, `analysis\landcover_match_example.py` and `analysis\trend_sensor_break.py` were copied from `data_look_2026-11-08\`, `h2_lenient_2026-11-09\` and `models_2026-11\`. The copies in this repository find the project folder through `common/config.py` instead of absolute paths. |
| `data_look_2026-11-08\` | `python analysis\data_look.py` | Reads 4.5 and `strips.csv`, the `wall_*` exports (counted with the census rule), the `drivers_vif` feature table, `trend_sensor_break\series.csv`, `spill_events\events.csv`. Writes five figures plus CSVs, `MANIFEST.csv`, `SUMMARY.md` into its own folder. Run after `models_2026-11\`. |
| `indices_2026-11-07\`, `indices_selection_2026-11\` | `python analysis\indices_explore.py --out <new folder> [--h4-table <csv>]` (about 9 min), then `python analysis\indices_selection.py --out <new folder> --inputs <the explore folder>` (about 6 min; `--inputs` defaults to the saved `indices_2026-11-07\`). Both refuse to write into the saved folder (`--overwrite-saved` overrides) and add a `run_log_*_rebuild.txt` and a provenance JSON beside the outputs. Rebuilt Nov 27 from the code in each folder's `run_log.txt`, which stays as the record. | Exploratory; they do not decide H1 to H5. **Checked Nov 27** (repo venv, Python 3.14.7; written to a folder outside Drive; the selection run read the rebuilt explore folder): all 24 files in the `indices_2026-11-07\` manifest match the saved ones in rows, columns and values, bit for bit except the four ML files (within 3e-15, float order in the parallel forests) and `spill_size_slopes.csv` (next sentence); the four figures are pixel-identical. All 7 files in the `indices_selection_2026-11\` manifest match bit for bit, and both gates passed. **One difference:** in `spill_size_slopes.csv` the columns `slope_with_H4_covariates` and `p_hc3_with_covariates` differ when the script reads today's `h4\h4_spill_table.csv`, because that table was rewritten on Nov 7 (21:42), after the saved run read it: the commodity group, so `crude`, was corrected for 8 spills (13 of the 18 spills were crude, now 16). With the earlier copy (`fixes_2026-11-07\3.1_h4_h5_rebuild\h4\h4_spill_table.csv`, via `--h4-table`) every column matches (largest difference 9e-16). With today's table the nine "late" spills are all crude, that covariate fit is singular, and the script uses a generalized inverse for it. |
| `spill_series\` | `python analysis\spill_series.py` (19 s) | Checked Nov 28: identical |
| `spill_detector\`, then `spill_detector_synth\` | `python analysis\spill_detector.py`, then `python analysis\spill_detector_synth.py` | Checked Nov 28: identical. The synth folder's `README.txt` was written by hand |
| `photo_check\` | `python discovery\spill_check.py --score` | Reads the team's photo check answers: the answer workbooks in `outputs\checks\spill_check\` if present, otherwise the recorded copy in `discovery\inputs\` (same rows, without the free-text notes). Checked Nov 28: identical |
| `every_spill\` | `python analysis\spills_landsat.py --every-spill` | Needs Earth Engine (NAIP) and the map data; not rerun. H4 and the map data read its saved `every_spill.csv` |
| `fixes_2026-11-07\` | `analysis\fix_2_1_weather_trend_rerun.py` (no arguments) and `analysis\fix_2_17_wet_springs.py [--draws 2000]`, plus the rerun scripts from 3.1. | One folder per fix. Checked Nov 28: fixes 2.1 and 2.17 identical (2.1's SUMMARY has a section written by hand). `data_look.py` also checked: all 22 figures and tables identical |

### 4D. The Oct 25 exploration (`exploration_2026-10-25\`)

Rebuilt Nov 27, 2026 from the code in each section's `run_log_X.txt` (which stays as the record), under
`analysis\exploration\`. Exploratory: leads, not findings. Every script takes `--out <new folder>` and refuses to write
into the saved folder (`--overwrite-saved` overrides); each also writes a `run_log_*_rebuild.txt` and a provenance JSON.
Checked Nov 27 on the project data with the repo venv (Python 3.14.7), written outside Drive. Sections F (a design) and
G (a list of lost Earth Engine jobs) have no analysis code.

| Section | Command | Writes | Check |
|---|---|---|---|
| A. Does rule 1 date real pipelines | `python analysis\exploration\a_rule1_dating.py --out <folder>` (20 s) | `A_matches.csv`, `A_matched_segments.csv`, `A_scores.csv`, `A_offsets.png` | all byte-identical. Reads `analysis\exploration\inputs\A_pipelines_inservice.csv` (in-service dates gathered from press releases, filings and trade press, with a source link per row; code cannot rebuild it, so it is kept as a recorded input; rerun on that copy Nov 27: byte-identical outputs) |
| B. How long a new strip lasts | `python analysis\exploration\b_strip_recovery.py --out <folder>` (30 s) | `B_recovery_curves.csv`, `B_by_group.csv`, `B_placebo.csv`, `B_recovery.png` | all byte-identical |
| C. One model with every factor (the poverty and age 65+ leads) | `python analysis\exploration\c_every_factor_model.py --out <folder> [--steps ...]` (about 33 min) | `C_features.parquet`, `C_cv_scores.csv`, `C_importance.csv`, `C_partial_dependence.csv`, `C_wls_coefficients.csv`, two figures | all exact, figures pixel-identical; poverty +0.74 [+0.39, +1.10] and age 65+ +1.23 [+0.86, +1.59] (GIS Day slide 10 notes) reproduce |
| H. Is the data on disk biasing the results | `python analysis\exploration\h_data_bias_check.py --out <folder>` (about 1 min) | `H_all_segments.parquet`, `H_holes.csv`, `H_representation.csv`, `H_reweighted.csv`, `H_dropouts.csv` | all exact; "1.76% becomes 1.69%" reweighted (GIS Day slide 4) reproduces (1.765 to 1.693) |
| D. What the pipe carries | `python analysis\exploration\d_products_operators.py --out <folder>` (10 min) | `D_commodity.csv`, `D_operators.csv`, `D_counts.csv`, `D_figure.png` | all byte-identical |
| E. Poor vs well-off pairs in imagery | `python analysis\exploration\e_pairs_chips.py --out <folder> [--features <C_features.parquet>] [--chips-dir <folder>]` (1 min; `--fetch-chips` pulls the NAIP chips through Earth Engine, not run in the check) | `E_pairs.csv`, `E_contact_sheet.png` | `E_pairs.csv` byte-identical; the contact sheet is a re-creation from the saved chips (layout not recorded). `E_observations.csv` was typed by hand after looking at the chips; the recorded file is in `analysis\exploration\inputs\` |
| I1. Lock the explore/confirm split | `python analysis\exploration\i_split.py --out <folder>` (under 1 min) | `I_split.csv` | byte-identical (SHA-256 `1ffc1e0b...153dd7`, the locked split) |
| I2. Models on the explore half | `python analysis\exploration\i_screen.py --out <folder> [--jobs N]` (8 to 18 min, a few GB; reads `I_split.csv` from `--out`) | `I_wls_coefficients.csv`, `I_gbm_importance.csv`, `I_interactions.csv`, `I_partial_dependence.csv`, `I_enet_coefficients.csv`, `I_strip_importance.csv`, `I_cv_scores.csv`, two figures | all exact, figures pixel-identical; `I_cv_scores.csv` within 5e-5 (the saved rows were pasted rounded to 4 decimals) |
| I3. Candidate screening on the explore half | `python analysis\exploration\i_candidates_pool.py --out <folder>` (12 min) | `I_quality_cd_by_*.csv`, `I_explore_pool*.csv` | all exact |

E and I read `C_features.parquet` from the saved folder by default (`--features` points at a rebuilt one).

## Stage 5. Publish: map data and the Project database

Run these two in this order, after 4.5 and 4.6.

| Step | Command | Reads | Writes |
|---|---|---|---|
| 5.1 Map data | `python publish\map_data.py [--out FOLDER]` (38 s on Nov 27) | 4.5 (through `load()`: **stale-cache warning**), 4.6 (`headline_D50`), the spill, sample and photo-check results | `outputs\maps\Group 10 map data\Group 10 map data.gpkg` (and a File Geodatabase, `Group 10 map data.gdb`, with the same layers) |
| 5.2 Project database | `python publish\project_database.py` | the map data GeoPackage from 5.1, plus current results (nothing new from Earth Engine) | `projects\Project database\` (`Group10_pipeline_project.gpkg`, `pct_less_1km.tif`, `symbology.json`) |
| 5.3 Web map files | `python publish\webmap\build_data.py [--out FOLDER] [--skip-tiles]` (the tile file took about 4 min) | the Project database from 5.2 | `outputs\publish\webmap\`: `pipeline_segments.pmtiles`, four GeoJSON layers, three CSV tables. Checked Nov 27: same content as the Nov 14 files (rows, fields, values, coordinates; tile data identical); only GeoJSON spacing and the PMTiles compression differ |
| 5.4 Hot spots on the 10 km hexagons (GIS Day slide 6) | `python analysis\hexagon_hot_spots.py --check` (about 10 s; reads `release-data\` by default, or `--webmap <folder from 5.3>`) | the hexagons and ecoregions GeoJSON | `outputs\results\hexagon_hot_spots_2026-11-15\` (`hexagons.csv`, `summary.csv`, `hexagon_hot_spots_map.png`). Gi* with 8 nearest neighbours, Benjamini-Hochberg 0.05. Checked Nov 27: 444 hot and 141 cold of 6,039, cutoff p 0.00479, hot by region 166 / 117 / 101, 6 neighbours 366 / 103, 10 neighbours 539 / 189, all equal to the talk (`tests\test_hot_spots.py` pins them). **Ties:** on a hexagon grid 6 centres are equally far, so 8 nearest neighbours picks 2 of 6 tied centres by coordinate rounding (the Project database's own hexagon layer gives about 452 to 457 hot). The script also runs tie-free distance-band neighbourhoods: ring 1 gives 319 hot and 77 cold, rings 1-2 gives 686 and 292, the same on both copies; 85% and 87% of their hot hexagons are in the talk's three regions (86% at k = 8), so the talk's conclusion holds |

**Checked Nov 27, 2026.** `publish\map_data.py` was run into a separate folder and compared with the map data the project used (written Nov 14 by the team's document script): all six layers matched, same rows, columns and values, geometry unchanged.

**No loop any more.** Until Nov 27, `ecoregion_bootstrap.sharing()` (step 4.6) read the segment lines from the map data, and the map data read `sharing.csv`. `sharing()` now reads the same lines from the statewide zone files (`measured_segments()`). Rebuilt that way on Nov 27, `sharing.csv` matched the saved file on all 296,191 segments (counts exact, positions within a nanometre). Clean-slate order: 4.5, 4.6, 5.1, 5.2.

**One field fills on a second run.** `analysis\hot_spots_by_spring.py` reads the map data, and the map data's `stretch` field (hot or cold stretch along a line) comes from its output. On a clean slate run 5.1, then `python analysis\hot_spots_by_spring.py --census` (it needs ArcGIS Pro's Python, `ARCPY_PYTHON`; 130 s on Nov 28), then 5.1 again. The second run changes only `stretch`: the hot spot script does not read that field. **Checked Nov 28 (clean slate):** this loop gives exactly the saved map data, and 5.2 from it matches the saved Project database in every layer, the raster and `symbology.json` (29 s); the only difference is one provenance hash in the `about_layers` table, because the saved database was built on Nov 9, before the map data file was rewritten on Nov 14. `hot_spots_by_spring.py`: all 13 tables, both GeoPackages and the figures match.

## Later analyses and the StoryMap (Nov 18-24, 2026)

Added after the order above was written. Each reads the census results of stage 4 (and the Project database of stage 5);
the docstring at the top of each script lists its inputs, outputs and options.

These read the Project database, which needs step 5.1's map data (see Stage 5). `people_analysis.py` calls
`every_pipeline_record.load()`, which can silently rebuild the headline cache: read the warning near the top first.

| Step | Command | Writes (under the project folder) |
|---|---|---|
| Emerging hot spots along the pipe (checked Nov 28: 6 files identical, 12 s; its SUMMARY.md was written by hand and its numbers agree) | `python analysis/emerging_hot_spots.py` | `outputs/results/emerging_hot_spots_2026-11-18/` |
| Why some hexagons are greener (checked Nov 28: 13 files identical, 5 min; step C makes six small Earth Engine reads) | `python analysis/greener_hexagons/greener_hexagons.py --step all` | `outputs/results/greener_hexagons_2026-11-22/` |
| People inputs: parcel outlines, parcel values, flood zones (run first) | `python prep/people_inputs.py parcels`, then `values`, then `flood` (each takes `--raw` and `--out`) | `raw/people/` (downloads, about 11 GB), `data/parcels/parcels_TX.gpkg`, `data/parcels/parcel_values.sqlite`, `data/flood/flood_TX.gpkg` (each with a `.sources.json`) |
| Parcels beside the pipe | `python analysis/people/people_parcels.py` | `outputs/results/people_2026-11-20/` |
| Flood zones, homes and schools (`sites` reads the emerging hot spots: run those first) | `python analysis/people/people_homes.py flood`, then `blocks`, then `sites` | same folder |
| Income, home value and land value (run last: it reads the flood and sites tables) | `python analysis/people/people_analysis.py` | same folder. **Checked Nov 28:** the Nov 20 script on the Nov 20 inputs gives all 29 saved files (about 52 min, 5.7 GB peak). With the fixed stacked-parcel rule only the land-value tests move (see README); two builds from the public inputs of `prep/people_inputs.py` are identical |
| Lidar canopy profiles | `python publish/storymap/lidar_profiles.py` | `outputs/publish/storymap_2026/lidar/` |
| 3D lidar scene (needs PDAL, which pip does not install. Checked Nov 28: the point thinning is not repeatable; three builds kept 1,426,140, 1,426,042 and 1,426,014 points) | `python publish/storymap/make_scene.py fetch --radius 0.75`, then `preview` | `outputs/publish/storymap_2026/lidar/scene/` |
| Cover and network images (checked Nov 28: identical, except the Texas base and inset, whose hill shading differs slightly, mean 1.6 of 255) | `python publish/storymap/make_cover_network.py cover`, then `network`, `texas`, `inset` and `orient` (`fig0` comes from `orient`) | `outputs/publish/storymap_2026/figures/` |
| Before and after aerial pair (checked Nov 28: identical with `--naip-year 2022`, because Planetary Computer now also serves the 2024 flight; `--segments` checked too, 18 chips identical) | `python publish/storymap/naip_swipe.py --opener 339-000641-35-1-2 --suffix _wide2022 --naip-year 2022` | same folder |
| StoryMap figures (checked Nov 28: all 16 identical) | `python publish/storymap/make_figures.py <figure function name>` | same folder |
| The tables the MCP servers and the dashboard read (checked Nov 28: 6 + 17 tables identical) | `python analysis/network_tables.py`, then `python analysis/agent_tables.py` | `outputs/agent/` |
| Land-cover class table, D50 table by class, paired class test (66 pairs), then the Land cover tiers chart. Checked Nov 27 against the saved files: the table is identical (4,915,391 rows, 99 wall exports, 41 s); the D50 table matches the Nov 15 write-up except two interval ends that write-up rounded twice (see the chart's docstring; 35 s); the test csv is byte-identical (about 2 min); the chart differs from the Nov 16 PNG only at those two ends. `--out`, `--cache` and `--table` move the files | `python analysis/landcover_class_springs.py [--out FILE]`, then `python analysis/landcover_d50_table.py [--out FOLDER] [--cache FILE]`, then `python analysis/landcover_class_test.py [--out FOLDER] [--cache FILE]`, then `python analysis/charts/land_cover_tiers_chart.py [--table FILE] [--out FILE]` | `outputs/results/landcover_class_test_2026-11-16/` (`landcover_class_springs.parquet`, `landcover_d50_table.csv`, `landcover_class_test.csv`, ...); the chart writes `outputs/figures/charts/Land cover tiers.png` |
| Class deck charts and the "Look at the data" charts (checked Nov 27: same values and identical images as the saved ones) | `python publish/charts/class_deck.py [--out FOLDER]`, then `python publish/charts/data_look.py [--out FOLDER]` | `outputs/figures/presentations/class_deck/` |
| GIS Day talk charts (checked Nov 27: same values and identical images). Run `data_look.py` first: it makes the histogram this reads (`--histogram FILE`) | `python publish/charts/gisday.py [--out FOLDER]` | `outputs/figures/presentations/gisday/` |
| Network map, spring 2026 (the picture behind the GIS Day title slide; checked Nov 27: pixel-identical to the Oct 22 file). Run before `gisday.py` | `python publish/charts/network_map.py [--out FILE]` | `outputs/maps/Talk and web map pack/figures/map_network_2026.png` |
| GIS Day lidar panel: height profile across segment 373-000942-35-0-11 (slide 10's 58 m strip and 6.6 m trees; checked Nov 27: identical; Planetary Computer, no account) | `python publish/imagery/lidar_profile.py [--out FOLDER]` | `outputs/figures/gisday_imagery/` |
| GIS Day spill panel: colour-infrared frames at spill S067 (checked Nov 27: `--source ee` identical; default `pc` NAIP identical, Sentinel-2 within 1 to 3%, an older processing version) | `python publish/imagery/spill_frames.py [--out FOLDER] [--source pc\|ee]` | same folder |
| GIS Day coverage and title photos (checked Nov 27: `--source ee` identical; default `pc` close, resampled differently) | `python publish/imagery/coverage_chips.py [--source pc\|ee]`, `python publish/imagery/title_photos.py [--source pc\|ee]` | same folder |
| StoryMap and dashboard (author's ArcGIS items) | `publish/storymap/build_storymap.py --dry-run`, `dashboard_build.py`, `update_webmap.py`, `upload_scene.py` with ArcGIS Pro's Python | ArcGIS Online (private) |

## Retired programs (Nov 14, 2026, FIX_PLAN DA14)

These October programs now stop at once with a "RETIRED" message, so a rerun cannot write old material back into the shared folder. The stop is `retired()` in `common\config.py`. To run one anyway, on purpose, set the environment variable `GEOG392_RUN_RETIRED=1` first.

| Program | Why it is retired |
|---|---|
| `analysis\spill_preview.py` | Writes `Spill results by spill.xlsx` by the Oct 11 rules (170 spills). The workbook is off Drive. Use the Project database's `spills` layer (172 events). |
| `geoai\width_check.py`, `width_kit.py`, `width_kit_guide.py`, `width_kit_results.py`, `width_calibration_explainer.py` | The width check is closed (Nov 8); the "about 9%" cleared-strip figure is no longer used. |
| `publish\story_map.py` | The StoryMap was dropped on Nov 14. The stop comes before the ArcGIS imports and any sign-in. |
| `publish\catalog.py` | Rebuilds the Oct 11 GeoParquet catalog from the October results. `publish\arcgis_metadata.py` has no stop; it fails because that catalog is off Drive. |
| `docs\handout.py` with no option, or with `--deck-assets` (not in Git) | The October handout and the October decks' numbers (2.2%, the 9% strip, the old spill map). `--map-data` (now `publish\map_data.py`) and `--map-pack` still run. |
| `docs\update_deck.js` (not in Git) | Builds the October class update deck and the October team plan. The final presentation is not built by it. |
| `docs\make_team_notebooks.py`, `make_explore_notebook.py`, `results_at_a_glance.py` (not in Git) | The notebooks and the October handout are off Drive. |

Also on Nov 14: `docs\build_docs.ps1` keeps only its `plan` target, and `docs\handout.py --map-pack` now writes its spills layer one row per event (172, with PHMSA's product), the same rows as the Project database (`event_spills()`; checked in memory against the installed layer: 172 rows, no field differs; the full `--map-pack` run was not repeated). `tests\expected_headlines.json` carries a note that it pins the dropped width-calibration method.

## Checking a rerun

From the repo root:

```
python -m pytest tests
```

On a fresh clone without the project data this gives **70 passed, 5 skipped** (Nov 27); with the data, 74 passed, 1 skipped.

`tests\test_talk_numbers.py` pins the talk numbers: the D50 headline (Texas, lone pipe, shared pipe), the H4a slope and its HC3 standard error, and the deciding rows of H2, H3 and H5. If a rerun moves a number, the test fails on purpose. Read the failure, then update the pins in one step: `python tests\test_talk_numbers.py --update [--slow]` and commit `tests\expected_talk_numbers.json` with a line saying why. The fast tier (4 tests) took 1.3 s on Nov 9. With `GEOG392_TALK_SLOW=1` (adds the 2,000-draw interval) it took 11.1 s. If the data folder is absent, the tests skip. `GEOG392_TALK_DATA` points at a different `results` folder.

## Not confirmed (list)

1. (Settled Nov 28: every step except stage 3 was rerun on a clean slate; see the note at the top.)
2. Run times for stage 3 (Earth Engine) are not recorded beyond the EECU-hours in `jobs_log.csv`. (Stage 4 times were recorded on Nov 28; stage 1-2 times: see those tables.)
3. (Settled Nov 28: the defaults of `draw_sample.py`, `draw_supplement.py`, `spill_zones.py`, `spill_rematch.py` and `site_landcover.py` reproduce the October outputs.) Not explained: the rebuilt zones hold 1,061 more zone IDs than the spring 2026 exports (up to 605 in one ecoregion); most likely zones with no usable pixels that Earth Engine leaves out of an export, but this was not proven.
4. The command for the sample's Landsat Earth Engine jobs, and which script exported `sample_v2_supp_*`.
5. (Settled Nov 28: the four-ring folder is `corridor.py` with `--pool`; see 4.2b.)
6. (Settled Nov 28: `h2_SUMMARY.md` is written by whichever H2 run finishes second.)
7. (Settled Nov 27: the `sharing.csv` and map data loop is gone; see stage 5.)
8. (Settled Nov 27: the indices folders are rebuilt as `analysis\indices_explore.py` and `analysis\indices_selection.py` and match the saved outputs; see 4C for the one difference, in the covariate columns of `spill_size_slopes.csv`.)
9. The exploration blocks of H4 and H5 are not rebuilt.
10. (Settled Nov 28: every script added on Nov 18-24 was rerun on a clean slate; see each row above. Still made by hand: `storymap_2026\lidar\s127_line.gpkg`, which `lidar_profiles.py` and `naip_swipe.py` read; the story text `story_text.md`, which is not in the repository; and the arguments of the Nov 22 cover still `cover_lidar_407.jpg`.)
