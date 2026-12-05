# analysis/: a guide

This folder turns the Earth Engine measurements into the results. There are many scripts because each one answers one
question. They are grouped below by that question. **Start with `every_pipeline_record.py`**: it makes the headline
number (1.76% less green within 50 m of the pipe). [`RUN_ORDER.md`](../RUN_ORDER.md) gives the order to run them in and
the command for each. The docstring at the top of every script lists its inputs, outputs and options.

## Words and codes you will see

- **Gap**: how much less green (NDVI) the land beside the pipe is than land of the same type 500 to 1,000 m away.
  Negative means less green.
- **Census** or **every pipeline**: all 296,191 one-km segments that have clean comparison land, measured from one
  median image per spring. **Sample**: 3,499 of those segments measured image by image in Sentinel-2, in more detail.
- **H1 to H5**: the five hypotheses.
  - H1: the land beside pipelines is less green (supported).
  - H2: spills of 50 barrels or more lose greenness that lasts to a second spring (not supported).
  - H3: the spill effect fades with distance from the spill point (supported).
  - H4: bigger spills have bigger effects (not detectable).
  - H5: a model can predict which segments spill next (just supported).
- **D48, D50, Gap 7, Fix 2.17, Part 3, plan v1.10**: labels from the project's working plan, which is not in this
  repository. They tell you which decision or check a script came from. You don't need them to run anything.

## The main results

| Question | Scripts |
|---|---|
| **How much less green is the land beside every pipeline? (H1, the headline)** | `every_pipeline_record.py` (headline and every spring), `ecoregion_bootstrap.py` (by ecoregion, intervals by whole pipeline), `data_rules.py` (shared rules for where to measure) |
| **How far from the pipe does it reach?** | `corridor.py` (every ring against its comparison ring, sample), `figure_profile.py` (ten 50 m bands), `figure_corridor.py` (corridor figure) |
| **Is it changing over time?** | `trend_sensor_break.py` (the 19-spring model with the 2018 sensor change), `weather_adjusted_trend.py`, `fix_2_1_weather_trend_rerun.py` (current rerun of it), `trend_checks.py` |
| **What goes with a bigger gap?** | `gap_drivers.py` (random forest and linear model), `drivers_vif.py` (overlap between predictors), `arcgis_forest.py` (ArcGIS Pro version), `explore_network.py` (open questions on the whole network) |
| **Does it differ by land cover?** | `landcover_class_springs.py` (input table), `landcover_d50_table.py` (gap by class), `landcover_class_test.py` (paired test), `landcover_match_example.py` (worked example of the like-for-like match) |
| **Where does it cluster? (hot spots)** | `hexagon_hot_spots.py` (10 km hexagons), `gi_star.py` (open-source Gi*, matches ArcGIS Pro), `hot_spots_by_spring.py`, `arcgis_gi_by_spring.py` (ArcGIS Pro version), `emerging_hot_spots.py` (change 2008-2026), `greener_hexagons/` (why some hexagons are greener) |
| **What happens at reported spills? (H2, H3)** | `spills.py` (Sentinel-2), `spills_landsat.py` (Landsat, back to 2010), `lenient_h2.py` (looser check set after seeing results) |
| **Do bigger spills do more? (H4)** | `h4_spill_size.py` |
| **Can we predict where spills happen next? (H5)** | `h5_stage1_population.py`, then `h5_stage1_models.py`, then `h5_stage2_test.py` |

## Checks on the main results

| Check | Scripts |
|---|---|
| Different ways of measuring the headline | `annual_lc_sensitivity.py` (yearly land-cover maps), `fix_2_17_wet_springs.py` (without the two wet springs), `man_made_check.py` (without roads and buildings), `size_standardized.py` (at the statewide mix of pipe sizes), `clearing_calibration.py` (clearing width) |
| How much of the pipe is covered | `coverage_estimate.py`, `how_measured_map.py` (map of what was measured, sampled or left out) |
| Landsat and Sentinel-2 on one scale | `landsat_scaling.py`, `map_conversion.py`, `wall_map.py` (one spring's statewide map) |
| How sure the spill results are | `spill_robustness.py`, `spill_timing.py`, `spill_synth.py` (synthetic control), `spill_model.py`, `spill_series.py` (when greenness fell and whether it came back), `spill_preview.py` (spill-by-spill sheet for checking photos) |
| Could a single spill be flagged? | `spill_detection.py`, `spill_detector.py`, `spill_detector_combined.py`, `spill_detector_synth.py`, `pixel_pilot.py` (how short a piece can be watched), `calibration_options.py` |
| Other vegetation indices | `indices_explore.py`, `indices_selection.py`, `emit_spectra.py` (NASA EMIT imaging spectroscopy at spills) |
| Looking at the data first | `data_look.py` |

## Side studies

| Study | Scripts |
|---|---|
| People near pipelines (income, home value, land value, flood zones, schools) | `people/` |
| Social vulnerability at spill sites | `spill_svi.py` |
| Methane plumes near gas lines (parked; not part of the main results) | `methane_plumes.py`, `methane_three_sources.py`, `methane_questions.py`, `methane_plants.py`, `carbonmapper_pixel_size.py`, `wells_near_plumes.py` |
| Where spills recur and why (PHMSA reports only) | `spill_recurrence/` (has its own README) |
| The Oct 25 open exploration, sections A to I | `exploration/` |
| A strip diagram of one pipeline route | `strip_diagram.py` |

## Tables for the AI tools

`agent_tables.py` and `network_tables.py` write the tables that the question-answering servers and the dashboard in
`agent/` read.

## Charts

`charts/` redraws two presentation charts (the yearly gap and the land-cover tiers).
