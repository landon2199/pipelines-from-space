# FREEZE_H4: how H4 is run (written Oct 25, 2026, before any H4 slope was fitted)

H4 (D48): larger spills cause larger and longer-lasting vegetation declines. The rule is D48
(`Notes/D48_draft_2026-10-18.md`, lines 58-73, with the rules for every test, lines 6-15, and the natural-land rule,
lines 95-174), approved by Landon to run exactly as written. This file fixes every choice D48 leaves open. It is not
changed after a slope is seen; a code bug found later is fixed in the code only and logged in `run_log_H4.txt`.

What had been looked at when this was written: the spill counts, the covariates (product, cause, ecoregion, barrels,
terrain) and a check that the published E1 and E2 can be recomputed from the per-spring table (they match to 1e-16).
Two spills' E1 and late values were printed while checking the merge (S031 and S028, below). No outcome was put against
barrels, and no slope was fitted. From before: the old-set Sentinel-2 size slopes (-0.017 to -0.020, not significant;
D48 "already seen"), and the H2 v2 group means (H2_SUMMARY, Oct 21).

## 1. The spills

Source: the v2 (re-matched) H2 runs, natural-land rule (D48) as primary, D50 events.

- Sentinel-2: `results/h2_sentinel2_v2/` (effects.csv, spill_springs.csv, spills_population.csv): the Sentinel-2 spill
  record (spills_statewide_v2, spills from mid-2018, its first spill June 12, 2018).
- Landsat: `results/h2_landsat_v2/` (same files): every event not in the Sentinel-2 record. All of them are dated before
  June 1, 2018 (the Sentinel-2 record's start; `leaks/figure_proposal.py`). "Mid-2018" = June 1, 2018. Landsat rows for
  spills in the Sentinel-2 record are not used (each spill counted once, in one sensor).
- The spill set is what H2 v2 used: D37 rule 2 (has a corrected line), rule 3, the spill's 50 m circle at least half
  natural (NLCD 41-43, 52, 71 on Annual NLCD 1985 and the year before the spill), at least one natural same-line
  comparison spot matched by D18 (strict). Wetland spill sites stay out (reported apart in H2). Nothing is re-filtered here.
- D50 events: reports within 50 m and 30 days are already one event in the v2 files, barrels summed.
- Co-located events (D48 "co-located reports merged with their barrels summed"): events of one sensor within 50 m with
  the same first spring after (`spills.colocated`'s test) are one row. The kept row is the one `spills.colocated` keeps
  (most barrels, then the earliest; this is the row H2 kept) and its barrels become the group's sum (total dose). Only one
  group: S031 (kept) with S028, 10 + 10 = 20 barrels.

Counts (from `h4_drop_counts.csv`, step 1 of the run log):

| step | Landsat (before mid-2018) | Sentinel-2 (mid-2018 on) | total |
|---|---|---|---|
| events | 90 | 82 | 172 |
| no corrected line | 7 | 1 | 8 |
| rule 3 (nothing reached soil or water and nothing burned, or at a station) | 2 | 3 | 5 |
| spill site not natural land (of which mostly wetland) | 45 (6) | 41 (6) | 86 (12) |
| no natural comparison spot: no natural spot on the line | 0 | 1 | 1 |
| no natural comparison spot: natural spots differ in land cover, soil or terrain (D18) | 21 | 16 | 37 |
| matched spills | 15 | 20 | 35 |
| merged (co-located) | 0 | 1 | 1 |
| H4a: no NDVI E1 (calendar first spring after not measured, or not yet) | 0 | 1 | 1 |
| H4a: missing covariate | 0 | 0 | 0 |
| **H4a analysed** | **15** | **18** | **33** |
| H4b: no late effect (spring +2 or +3 not measured yet or missing) | 0 | 10 | 10 |
| H4b: missing covariate | 0 | 0 | 0 |
| **H4b analysed** | **15** | **9** | **24** |

Clusters (EPA Level III ecoregions): 8 in H4a, 7 in H4b. Products in H4a: crude oil 22, natural gas (liquids) 7, refined
product 3, highly volatile liquid 1. Excavation causes: 3. Barrels: 5 to 4,153 (median 67).

## 2. Outcomes

- **E1** (H4a): NDVI, 50 m circle, as published in effects.csv: the calendar first spring after the spill (D48) of the
  spill site minus the mean of its matched same-line spots in the same passes, minus the mean of that difference over all
  springs before (BACI). Empty when the calendar first spring has no data.
- **Late effect** (H4b): the mean of the calendar springs +2 and +3 (first spring after + 1 and + 2), each minus the
  same before mean. Both springs are required (the literal "mean of springs +2 and +3"); a spill with only one of them
  has no late effect in the primary run. Computed from spill_springs.csv; spring +2 equals the published E2 (checked).
- Negative = the site lost more greenness than its spots.

## 3. Covariates (exact definitions and sources)

| term | definition | source |
|---|---|---|
| log10 barrels | log10 of the event's barrels (D50 sum; co-located events summed) | effects.csv `barrels` |
| crude | 1 if the product group is "Crude oil", else 0 (refined product, natural gas liquids and highly volatile liquids are the reference) | effects.csv `commodity_group` |
| excavation | 1 if the PHMSA cause contains "EXCAVATION" (excavation damage), else 0 | effects.csv `cause` |
| hand_m | height above nearest drainage (m), mean over the spill's 50 m circle (rings 0-25 and 25-50 m, weighted 1:3 by area) | Sentinel-2: effects.csv `hand_m`; Landsat: `geog392_zone_stats/spills_2010*_fixed.csv` (`hand_m_mean`), same weighting (the two tables agree exactly, r = 1.0, at the 20 spills in both) |
| slope_deg | slope (degrees), same circle and weighting | as hand_m (`slope_deg`, `slope_deg_mean`) |
| landsat | 1 for a Landsat spill, 0 for Sentinel-2 (the sensor term) | sensor assignment above |

**Missing covariates:** complete cases; a spill missing any covariate is dropped and counted. None is missing.

## 4. The model

OLS, one row per spill: `y = b0 + b1 log10(barrels) + b2 crude + b3 excavation + b4 hand_m + b5 slope_deg + b6 landsat + e`,
with y = NDVI E1 (H4a) or the NDVI late effect (H4b). The slope tested is b1 (NDVI per tenfold barrels). Each test uses
every spill it can (H4a n = 33, H4b n = 24). Also given as a percent: b1 divided by the mean NDVI of the spots before
(D48 effect sizes).

## 5. Decisive p-value: wild cluster bootstrap over ecoregions

- Restricted (null imposed; WCR): fit the model with b1 fixed at the null value b0* (y - b0* x regressed on the other
  terms); bootstrap y* = restricted fit + v_g x restricted residual.
- Weights v_g: Webb's six-point distribution (+-sqrt(1/2), +-1, +-sqrt(3/2), each 1/6), one per ecoregion per draw
  (Webb 2014; Cameron, Gelbach and Miller 2008).
- Statistic: t = (b1 - b0*) / SE_CR1, cluster-robust by ecoregion with the small-sample factor G/(G-1) x (n-1)/(n-k),
  recomputed in every draw.
- 9,999 draws, numpy default_rng(392), drawn afresh for each test (each test starts from seed 392).
- One-sided p for a negative slope (H1: b1 < 0, null b0* = 0): p = (1 + #{t* <= t_obs}) / (9,999 + 1).
- 95% interval: inversion of the same restricted bootstrap (the same weight draws for every candidate value), all b0* on
  a 0.0005 grid over b1 +- 10 SE_CR1 for which the share of t* <= t_obs lies between 0.025 and 0.975.

## 6. Beside it (reported, not deciding)

- **HC3**: OLS with HC3 errors; one-sided p from t with n - 7 degrees of freedom; 95% t interval.
- **Huber**: robust regression (statsmodels RLM, HuberT, default tuning 1.345, MAD scale), same terms; slope, its
  standard error and a one-sided normal p.
- **Leave-one-out**: refit the OLS dropping each spill once; report the smallest and largest b1 and the spill dropped.

## 7. Verdict

Supported when b1 < 0 with one-sided wild-bootstrap p < 0.05 for both H4a and H4b (intersection-union; Berger 1982).

If not supported:
- **Smallest detectable slope**, per half: -(t_0.95,df + t_0.80,df) x SE_HC3(b1), df = n - 7 (one-sided alpha 0.05, 80%
  power; the same form as `common.stats.smallest_detectable`, plan Section 8).
- **Test against -0.02 NDVI per tenfold barrels** (smallest effect of interest; Lakens 2017), per half: H0 b1 <= -0.02,
  H1 b1 > -0.02, restricted wild cluster bootstrap with b0* = -0.02 (as section 5), p = (1 + #{t* >= t_obs}) / 10,000;
  the HC3 version beside. Reading: if both halves reject (p < 0.05), "no effect worth caring about"; if not, "no evidence
  either way" for the half that does not.

## 8. Secondaries (reported, none decides H4)

- **NDMI**: H4a and H4b exactly as above with NDMI E1 and the NDMI late effect; wild-bootstrap p Holm-adjusted across
  the two (D48: other indices secondary, Holm 1979).
- **Springs to recovery (discrete-time hazard)**: each H4a spill is followed through its calendar springs after
  (k = 1, 2, ...), up to spring 2026, and stops (censored) at its first calendar spring with no measurement. It
  "recovers" in the first spring whose NDVI BACI effect (that spring's difference minus the before mean) is >= 0, back to
  at least its own level before. One row per spill and spring at risk; logistic model: recovery ~ spring dummies
  (k = 1, 2, 3 or later) + log10 barrels + landsat. Errors clustered by ecoregion; one-sided p for a negative barrels
  coefficient (larger spills recover more slowly). Shown beside: the share of spills recovered by springs 1, 2 and 3,
  under 50 barrels vs 50 or more. Too few events for the full covariate set, so only the sensor term is kept.
- **Photo-check labels (descriptive)**: the hand check's "new damage" label (Yes / No / Unsure, every_spill.csv
  `photo_dmg`) for the H4 spills that have one: count, median barrels, mean NDVI E1 and late effect per label. No test.

## 9. Sensitivities (reported beside, never deciding)

- H4a on the H4b spills only (one common set).
- Late effect allowing one of springs +2 / +3 when the other is missing.
- Product restricted to crude vs refined (the literal two groups): spills of other products dropped.
- Each sensor alone (no sensor term).

## 10. Where D48 is ambiguous and what I chose

1. **"Mid-2018."** The Sentinel-2 spill record's start (June 1, 2018). Every spill in that record uses Sentinel-2;
   every other spill (all earlier) uses Landsat. The project's other cut-off (May 1, 2018, the first Sentinel-2 spring)
   would leave two May 2018 spills (S084, S085) in neither sensor.
2. **"Co-located reports merged with barrels summed."** D50 events already sum barrels within 50 m and 30 days. On top,
   events at one place with the same first spring after (H2's merge) are merged and their barrels summed (H2 kept the
   larger instead). One case: S031 + S028 = 20 barrels, S031's measured effect.
3. **"Crude vs refined product."** The data have four groups. Primary: crude (1) vs every other product (0), so no
   spill is dropped for its product. The literal two-group version (other products dropped) is a sensitivity.
4. **"Excavation vs other causes."** Cause text contains "EXCAVATION" vs anything else.
5. **"Late effect (mean of springs +2 and +3)."** Calendar springs +2 and +3, both required; one-spring version as a
   sensitivity.
6. **"The same model" for H4b.** Same terms; each half uses every spill it has (n 33 and 24), not one common set (the
   common set is a sensitivity).
7. **Sample per half under intersection-union.** Each half tested on its own spills (point 6).
8. **Wild bootstrap form.** Restricted (null imposed), CR1 t statistic, one-sided p with the +1 correction; interval by
   test inversion of the same bootstrap.
9. **Leave-one-out.** One spill at a time (not one ecoregion).
10. **Smallest detectable slope.** HC3 standard error with t quantiles (80% power, one-sided 0.05).
11. **"Springs to recovery."** D48 gives no recovery threshold: back to the spill's own level before (BACI effect >= 0);
    the hazard model keeps only barrels and the sensor term.
12. **Barrels below 1.** log10 of the barrels as given (no floor; the earlier exploratory code floored at 1). The smallest
    is 5 barrels, so this changes nothing.
13. **Clusters.** EPA Level III ecoregion as stored with each spill (8 in H4a, 7 in H4b, fewer than D48's "about 11").
14. **Terrain for Landsat spills.** The same fixed-value exports and weighting as the Sentinel-2 ones (identical where
    both exist).
