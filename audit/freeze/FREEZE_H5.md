# H5 freeze (stage 1, Oct 25, 2026)

H5 asks: does a model trained on spills before 2023 rank the 2023-2026 spill segments above random?
This file fixes everything before the 2023-2026 labels are read. The rule is D48 (Notes\D48_draft_2026-10-18.md).
Stage 1 did not read, count or look at any spill dated on or after Jan 1, 2023 (one exception, see the last section).
Every code block and its output is in `run_log_H5.txt` in this folder. Seed 392 throughout.

## 1. Population

- Census segments (with a clean comparison ring): 296,191.
- On hazardous-liquid lines (every RRC commodity group except natural gas): **116,500**
  (crude oil 55,672; highly volatile liquid 41,681; refined product 14,766; other 4,381). This matches D48's 116,500.
- **Natural-land rule for segments:** a segment is eligible only if at least half of its 0-50 m band's pixels are
  forest (NLCD 41-43), shrub (52) or grassland (71). Land cover is NLCD 2021 (provisional, D48), from the band pixel
  counts in `exploration_2026-10-12\3_segment_class.parquet`. Class 21 (developed, open space) counts as not natural,
  as D48 says for provisional runs. Water, barren, crops, hay, built-up and wetland count as not natural.
- Result: **61,928 eligible (natural) segments** on 702 T-4 systems. 52,413 were not natural; 2,159 had no
  land-cover row and are left out.
- Eligible by service and status: transmission in service 43,132; transmission abandoned 4,597; gathering in service
  9,396; gathering abandoned 4,798; revoked 5.

## 2. Labels

### Primary: a D30-list spill (re-matched set, v2)
- Source: `outputs\zones\statewide\spills_2010_v2.gpkg` (layers spills_matched and spills_unmatched), read with
  `date < '2023-01-01'` inside the read.
- Before 2023: 148 reports (143 matched, 5 never matched). Two are second reports of one event (D50 merge:
  S114 with S113, S122 with S121), so 146 events.
- **Placing a spill on a segment:** the piece of its corrected line (`rrc_line_corrected`) nearest the spill point.
  Results: 85 on a hazardous-liquid census segment; 47 sit on a piece that is not in the census; 14 have no corrected
  line (left out and counted, D48); 2 sit on a corrected line coded natural gas (outside the population).
- **Natural-land rule for spill sites:** the spill's 50 m circle must be at least half natural
  (`spill_circle_natural >= 0.5` in `spills_landsat_2010_rings_v2\spills_population.csv`, which uses the D48 rule on
  Annual NLCD with 1985 as "before the pipeline"). The segment must also be eligible (section 1).
- Training labels: **33 spills on 32 segment-years** (2011-2022). By year: 2011 2, 2012 2, 2013 9, 2014 2,
  2015 2, 2016 6, 2017 3, 2018 2, 2019 2, 2020 1, 2021 1, 2022 1.
- 13 segment-years with a D30 spill whose site is not natural are left out of the training panel (neither spill nor
  non-spill).

### Secondary 1: spills of 50 barrels or more
- The primary spills with `barrels >= 50` (16 of the 33 before 2023). No new model: scored with the primary M2.

### Secondary 2: all PHMSA right-of-way releases
- Every PHMSA Texas onshore accident with LOCATION_TYPE "PIPELINE RIGHT-OF-WAY", any product, any size
  (`code (do not edit)\outputs\phmsa_texas_accidents.gpkg`, from the PHMSA file updated Sep 3, 2026).
- Placed on the nearest hazardous-liquid piece within 100 m. It counts if that piece is an eligible census segment.
- Before 2023: 365 reports (359 events after merging reports within 50 m and 30 days); 95 labels on 93 segments.
- **This secondary has its own model (M2_allPHMSA),** trained on these labels with the same predictors.

### Secondary 3: in-service transmission lines only
- The primary test restricted to segments with `service == "Transmission"` and `status == "In service"` (both the
  spill segments and the comparison segments). Primary M2 scores.

### Secondary 4: distance-only null model
- Score = minus the distance (km) from the segment midpoint to the nearest earlier D30 spill event. No fitting.

## 3. Predictors (each uses data up to year t-1 only)

The panel row is (segment, year t). "Earlier" means a spill in a year before t.

**M0, spill history (7):**
- log(1 + number of earlier D30 events within 1 km, 5 km and 25 km of the segment midpoint) (3);
- log(1 + number of earlier D30 events on the same T-4 system, by the corrected line's permit) (1);
- log(1 + number of earlier PHMSA right-of-way events within 1 km, 5 km and 25 km) (3).
- History uses every D30 event, natural or not, placed or not (its reported point).

**M1 = M0 + pipe attributes and land cover (40 more columns):**
- log10 diameter (with a missing flag), log10 segment length, log10 line length, log10 system km, log10 operator km,
  log10 lines within 50 m, twin drawing;
- band shares of forest, shrub, grass, pasture plus crops, wetland and developed land, and the band crop share;
- one-hot: commodity group, service, interstate type, location accuracy (QUALITY_CD), system type (SYSTYPE) and
  ecoregion. Levels with fewer than 30 segments are pooled; the most common level is the reference.
- **Not used: status.** The map is from Oct 2026, and a line can be abandoned after a spill, so status could leak the
  test outcome. All other attributes are also from the 2026 map; no dated version exists.

**M2 = M1 + satellite record through spring t-1, and never after spring 2022 (8 more):**
- Each spring's NDVI gap (0-50 m band minus comparison ring) and comparison-ring NDVI are turned into percentiles
  among the eligible segments that spring. This puts Landsat (2008-2017) and Sentinel-2 (2018-2022) on one scale
  without the project's cross-sensor line, which is fitted on 2026 images.
- Gap percentile at spring t-1; mean and minimum over springs t-3 to t-1; change = that mean minus the mean of all
  earlier springs from 2008; comparison NDVI mean over t-3 to t-1 and its change; flags for no recent springs and
  no earlier springs. Missing percentiles are set to 0.5 and changes to 0.
- For the test window (t = 2023) the springs are 2020-2022, so no 2023-2026 spill can show up in the predictors.

All columns are standardized with the training panel's mean and SD.

## 4. Panel, model and tuning

- Panel: 61,928 eligible segments x years 2010-2022 = 805,051 rows after the 13 left-out rows; 32 spill rows.
  The all-PHMSA panel has 805,064 rows and 93 release rows.
- Model: ridge (L2) logistic regression (scikit-learn, lbfgs, intercept not penalized).
- Tuning: 5 folds grouped by T-4 permit and stratified by label (StratifiedGroupKFold, seed 392); the score is the
  pooled out-of-fold AUC over panel rows. Grid: C = 10^-4 to 10^1 in steps of 10^0.5 (11 values). Ties go to the
  smaller C (stronger penalty). Each model and each backtest is tuned on its own.
- **Chosen C (final fit on 2010-2022):** M0 0.01; M1 0.0032; M2 10 (the grid's top, weakest penalty);
  M2_allPHMSA 0.032. Every grid value is in `h5_tuning.csv`; coefficients in `h5_coefficients.csv`.
- Worth knowing: the fitted spill-history coefficients are negative for the nearby counts (spills rarely repeat on
  the same natural-land segments) and positive for the same-system count.

## 5. Backtests (pre-2023 data only)

Same rules as stage 2: train on the years shown, score at the window's first year, compare the window's spill
segments with eligible segments more than 1 km from every D30 event in the window.

| Backtest | Train | Window | Spill segments | M0 | M1 | M2 | Distance-only | M2, 50+ bbl | M2_allPHMSA (all releases) |
|---|---|---|---|---|---|---|---|---|---|
| A | 2010-2016 | 2017-2022 | 10 | 0.555 | 0.666 | 0.657 | 0.668 | 0.670 (6) | 0.543 (39) |
| B | 2010-2018 | 2019-2022 | 5 | 0.469 | 0.801 | 0.728 | 0.428 | 0.758 (3) | 0.501 (16) |

With 5-10 spill segments these are very noisy. They were run once, after this whole method was written, and nothing
was changed after seeing them.

## 6. Score files (scored at t = 2023 for the 2023-2026 window; 61,928 rows each)

Columns: segment_id, T4PERMIT, commodity_group, service, status, ecoregion, score. Internal only (plan 9.5).

| File | SHA-256 |
|---|---|
| h5_scores_M0.parquet | 82268a4963115c8404139e038b5be5e172fefc383f5e885ea8a3683c82accf58 |
| h5_scores_M1.parquet | 55c78063b78b38de5a8aeaa4e6073a2a9090092f641080a5e0ee3af16a682085 |
| h5_scores_M2.parquet | d74128dd68bd1de82bbc189c00322c042428f39e90c462125085afc41aa29c8e |
| h5_scores_distance_only.parquet | 19a9728d87a4866eb4be6aee888b52b024b21cd75c63bfbd978e714cb5c1713b |
| h5_scores_M2_allPHMSA.parquet | 9080294537d9a7d5d93ba5efff7bbaa5218e3ba645c7c91f4ebfde01461f3be4 |

Other files: h5_population.parquet (0bb81afd...e775281), h5_segments_geom.parquet (1385670d...5c6a5ad2),
h5_spills_pre2023.csv (94f8456a...59735216), h5_phmsa_row_pre2023.csv (a62368bb...87ef94),
h5_backtest.csv, h5_tuning.csv, h5_coefficients.csv (full hashes in run_log_H5.txt).

## 7. Stage 2 procedure (run once)

1. Check the five score files against the SHA-256 values above. Stop if any differs.
2. **Test spills (primary):** read `spills_2010_v2.gpkg` with `date >= '2023-01-01'` (the file holds the PHMSA file
   of Sep 3, 2026; nothing later). Place each spill exactly as in section 2 (nearest piece of the corrected line).
   Keep it if the piece is an eligible census segment AND `spill_circle_natural >= 0.5`. Report every drop by reason
   (no corrected line, piece not in census, gas-coded line, segment not natural, site not natural).
3. **Positives:** eligible segments holding a kept test spill. **Negatives:** eligible segments whose line geometry is
   more than 1,000 m from the reported point of every D30 test event (kept or not; duplicates merged as D50).
   Segments in neither group are left out.
4. **AUC** of M2 scores, positives vs negatives (ties count half).
5. **Permutation p (one-sided):** 10,000 draws; each draws as many segments as there are positives, at random without
   replacement from positives plus negatives, and computes the AUC against the rest. p = (1 + draws with AUC >= the
   observed) / 10,001.
6. **95% interval:** 10,000 bootstrap draws of whole T-4 systems (with replacement) among the systems of positives and
   negatives; AUC with each segment weighted by its system's count; percentile 2.5 and 97.5. Draws with no positive
   or no negative are skipped and counted.
7. **Primary decision:** supported if AUC > 0.5 and p < 0.05.
8. **Secondaries (one Holm family of 5, alpha 0.05, one-sided):**
   (a) M2 beats M1: paired permutation, 10,000 draws; each segment's M1 and M2 percentile ranks (among positives plus
   negatives) are swapped with probability 1/2; statistic AUC(M2) - AUC(M1); p as in step 5.
   (b) 50+ bbl: positives limited to kept test spills of 50 barrels or more; M2 scores; steps 4-5.
   (c) all PHMSA right-of-way releases: test releases from `phmsa_texas_accidents.gpkg` with date >= 2023-01-01,
   placed and kept as in section 2 (secondary 2); negatives more than 1 km from every test release;
   M2_allPHMSA scores; steps 4-5.
   (d) in-service transmission only: steps 3-5 with both groups limited to in-service transmission segments; M2.
   (e) M2 beats the distance-only null: as (a), with distance-only in place of M1.
   "Satellites add something" only if (a) passes after Holm. Intervals (step 6) are reported for every AUC.
9. **Random draws:** one generator, `numpy.random.default_rng(392)`, used in this order: primary permutation,
   primary bootstrap, then (a) to (e), each its permutation then its bootstrap.
10. Report the smallest detectable AUC with each result (D48: about 0.68 with 17 test spills). Rerun on Annual NLCD
   when the D46 census exports land; the verdict is final only after that (D48 rules).

## 8. Where D48 is ambiguous and what I chose

- **Population:** "hazardous-liquid lines" = every RRC commodity group except natural gas (crude, HVL, refined, other),
  since that gives D48's 116,500.
- **Natural rule for segments:** at least half the 0-50 m band natural, on NLCD 2021 with class 21 not natural
  (the provisional rule). The "before the pipeline" map is not used for segments until D46 lands.
- **Natural rule for spill sites:** the 50 m circle at least half natural (D48's "site counts if at least half its
  pixels are natural"), from the existing D48 site table; not the stricter "every ring" rule used for H3.
- **Both must pass:** a spill is a positive only if its site and its segment are both natural.
- **Non-natural spills are not negatives:** their training rows are dropped, and in the test the 1 km exclusion uses
  every D30 test event, natural or not.
- **Re-matched set:** spills with a corrected line (D37 rule 2). Rule 3 (reached soil or water) is not applied; H5
  ranks where spills happen, not whether they are visible.
- **Placement:** the piece of the corrected line nearest the spill; a spill whose piece is not in the census is not
  moved to a nearby census segment.
- **All-PHMSA secondary retrains** on all-PHMSA labels (its own M2 model), because its outcome differs. The 50+ bbl
  and in-service transmission secondaries reuse the primary M2 scores.
- **Natural rule for the all-PHMSA secondary** is applied only through the segment, because non-D30 releases have no
  site land-cover table.
- **Distance-only null:** minus the distance to the nearest earlier D30 event; not fitted.
- **Holm family:** the five tests in step 8. D48 does not list them; this is my reading of "Holm across the
  secondaries".
- **Paired test:** a paired rank-swap permutation (D48 says only "paired").
- **Status left out of M1** (leakage); land cover and pipe attributes come from maps dated after some training years
  (no dated versions exist).
- **Satellite scale:** per-spring percentiles in place of the 2026 cross-sensor line.
- **Backtests:** two (A: 2010-2016 to 2017-2022; B: 2010-2018 to 2019-2022), because B alone has only 5 spills.
- **Draws for the system bootstrap:** 10,000 (D48 does not say).
- **What was seen:** while finding the spill files, a search of `spills_landsat_2010_rings_v2\SUMMARY.md` showed one
  line of that existing team summary, which names one merged 2025 event (date and barrels). No 2023-2026 spill was
  read, counted or used in this stage, and no scores were looked at against it. The total D30 count (175, published
  in the plan) minus the 148 before 2023 also gives the number of raw 2023-2026 reports; that number was not used.
