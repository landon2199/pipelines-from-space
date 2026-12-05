# Raw inputs: where each one came from

Written Nov 9, 2026 (FIX_PLAN item 3.7). This file lists every raw input the results are made from. For each one it gives the source, the download date (when anything records it), where the copy lives, its size and its SHA-256 checksum, and how to cite it.

Read these rules first.

- **"Origin not recorded"** means no code, README, log or note says where the file came from. We say so rather than guess.
- **"File date"** is the file's last-modified date on the Drive copy. It is not always the download date. It is a clue, not a record.
- **Paths** are under `projects\` (the team's shared Drive folder). `data\` there holds the raw downloads. `code (do not edit)\outputs\` is the repo's own folder (ignored by Git).
- **This file is in the repo root.** The downloads live in the project folder's `data\`, outside the repo.
- **Checksums** were computed on Nov 9, 2026 with Python `hashlib` (SHA-256, 4 MB chunks). No file was over 5 GB, so none was skipped. The largest is the RRC statewide pipelines file at 420.7 MB. To check one file, run `from common.provenance import file_sha256` from the repo root and call `file_sha256(path)` (chunked reads, `file_sha256()` in `common/provenance.py`), then compare with the value below.
- The satellite images (Sentinel-2, Landsat, NAIP) are never downloaded. Earth Engine measures them in the cloud. Those sources are listed at the end.
- No keys, tokens or passwords appear here. Earth Engine and NASA Earthdata sign-ins are the user's own and are not stored in the repo.

## 1. Railroad Commission of Texas (RRC) pipelines

| Item | Detail |
|---|---|
| Source | RRC "Pipeline Layers by County" (ArcView shapefiles, updated twice a week), from rrc.texas.gov, Resource Center, Research, Data Sets Available for Download. One `pipeline<county FIPS>.zip` per county plus `pipelineFED.zip`. Download link in `prep/download_rrc_pipelines.py` (`LINK` and `ACTION`). |
| Downloaded | 2026-10-06 22:28:22 to 22:37:30 UTC, 193.4 MB in 255 files (`data\statewide\SOURCES.md`). |
| Made with | `prep/download_rrc_pipelines.py`, then `prep/build_statewide_pipelines.py` (merged 2026-10-06). |
| Per-file checksums | Every downloaded county zip has its size and SHA-256 in `data\statewide\pipelines_texas_rrc_20261006_manifest.csv`. The zips themselves are not kept in the project folder (not confirmed where they are; the manifest is what remains). RRC updates the layers twice a week and rewrites every zip: a new download on Nov 28 differed in 239 of 255 counties (about 4% of lines gone or new), so the saved GeoPackage below is the recorded raw input, not something a new download can rebuild. |
| Coordinates | As published, NAD27 latitude and longitude. Converted to EPSG:6579 with NOAA NADCON5 grids (installed 2026-10-07). |
| Cite as | Railroad Commission of Texas. Pipeline layers by county (digital map data). Accessed October 06, 2026. |

| File | Bytes | SHA-256 |
|---|---|---|
| `data\statewide\pipelines_texas_rrc_20261006.gpkg` (497,884 lines, layer `pipelines`) | 420,708,352 | `fc6417b332f2e3b0f03571e1405b2130c79ff71b3b8a08fbc216f16b9fe91280` |
| `data\statewide\pipelines_texas_rrc_20261006_manifest.csv` | 36,870 | `3a94fc3a00c0c893e8c8baf7327d04dab61c618e43aac2617fb827d0ab8d049a` |
| `data\statewide\pipelines_texas_rrc_20261006_summary.csv` | 997 | `02739d0328eefeeecfe0bd0dd5455c6303967a4791640f1f45a96e4096d56ac9` |

Note: `data\starter\pipelines_central_great_plains.gpkg` (9,293,824 bytes, file date 2026-10-05, SHA-256 `d863d07e83d13660fac351287847e8a802d2b4ecc086d4412529919dad172446`) is one region's pipelines from an earlier RRC download. Its origin is **not recorded** (no code, README or note names the download date or link). It is a practice file; the results use the statewide file above.

### RRC new pipeline construction reports (used for the "when did this strip appear" rule, D37 rule 1 and the data rules)

| Item | Detail |
|---|---|
| Source | Texas Railroad Commission, New Pipeline Construction Reports (16 TAC 8.115), https://www.rrc.texas.gov/pipeline-safety/reports/new-pipeline-construction-reports (`data\rrc_construction\SOURCE.txt`). |
| Downloaded | 2026-10-25 20:53 CDT, with the project lead's OK: 19 yearly PDFs (FY2008-FY2011, CY2012-CY2026; 2026 through Sept 18). Untrusted input: parse only, never run. |
| Cite as | Railroad Commission of Texas. New pipeline construction reports, 2008-2026. Accessed October 25, 2026. (Citation wording is ours; the source file gives no preferred citation.) |

| File | Bytes | SHA-256 |
|---|---|---|
| `2008_fiscal_year_pipeline_construction.pdf` | 555,459 | `37fd6b986f2b58ffaa756ddcfce79858fab4c0e7f641a63f20f6ffdf59adbea4` |
| `2009_fiscal_year_pipeline_construction.pdf` | 566,585 | `2efd85398632709f691e8e6cb42e7c9fc94f6060ba4167649451df439fd64618` |
| `2010_fiscal_year_pipeline_construction.pdf` | 388,624 | `db50d1e08a722af1422d208d3e64ec2cbb39f4cfb7a32ae534180ac2b793a3c8` |
| `2011_fiscal_year_pipeline_construction.pdf` | 622,558 | `0a18f8382e29d3f9d039ba88a05cf78e3113c922a201f56198ae97c165694520` |
| `2012_calendar_year_pipeline_construction.pdf` | 373,071 | `18136371a9c5608410377b9663f1db3e4faf4dfe521a8987dbe5318b4c52ef54` |
| `2013_calendar_year_pipeline_construction.pdf` | 302,749 | `665050681fcc13045ba74812858130e6b9984467a8205906cd56badf56773f9b` |
| `2014_calendar_year_pipeline_construction.pdf` | 209,313 | `1c5d8e0015d26952077d218da295fd22e69ae905a9b9df33b85433d5afb55f6d` |
| `2015_calendar_year_pipeline_construction.pdf` | 154,979 | `30010c9b1d749207817972278a07f074e435676660f864c4aebe3d5edac9a92f` |
| `2016_calendar_year_pipeline_construction.pdf` | 318,287 | `ed334641254802dddafb7f083ac43af3e080af6eb006a59432f7cc089759724c` |
| `2017_calendar_year_pipeline_construction.pdf` | 320,500 | `15634259fd3dbd888f52c4cdc7312867ebdb372501fa1be5809d4d7b2360ea5b` |
| `2018_calendar_year_pipeline_construction.pdf` | 320,482 | `f69bd4456949dceea9d529f17c30bb6c3be8e7cbd59c7637cf6b4e30e0428676` |
| `2019_calendar_year_pipeline_construction.pdf` | 832,815 | `81d7784018c0addc2b5b8b0ae6e5d58ab5bed1dd39bc2ee908bf4fb9bef679bd` |
| `2020-new-construction-reports-thru-12-4-2020.pdf` | 141,497 | `77bd1a8b08a8fd8dbad58f531182edc79e545c360a8ad156e207f8201eb3bdc2` |
| `2021-new-construction-reports-final.pdf` | 240,832 | `537543b23505d9f3ae3fa901dd398c9f12b13002c4ea752714741478e700698f` |
| `2022-calendar-year-pipeline-construction.pdf` | 176,171 | `ea0e7ce7ed57f6b208871f8b33603408f4fc1bd31e6ab71490b6c67ffe1d3c45` |
| `2023-cy-pipeline-construction_dec31-2023.pdf` | 91,132 | `43e5efccdcbb00c9de3b0d334b9ec5b64c6c7b462538cd73f0519f04656bc56b` |
| `2024-cy-pipeline-construction_dec31-2024.pdf` | 116,912 | `06c2b4ccdbedf9e32efbb9b2df770cb1932606e38f73fb0db7eaec6e39192c32` |
| `pdf_2025-cy-pipeline-construction_dec31-2025.pdf` | 585,404 | `b8db0b5a2de9b505b2da7b23078d110188c4ba794c9493a9046ae50b16d2d692` |
| `pdf_2026-cy-pipeline-construction_sept18-2026.pdf` | 461,263 | `0cdfc506af55643350bc8c0f401182df11eaee22055d908dccfe02325aa074fa` |

(All 19 are in `data\rrc_construction\`.)

## 2. PHMSA hazardous liquid accident reports

| Item | Detail |
|---|---|
| Source | PHMSA, "Hazardous Liquid Accident Data - January 2010 to present (ZIP)", from PHMSA's accident and incident data page, https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data (`spills/phmsa_texas.py` line 12; `spills/README.md`). PHMSA's site blocks scripts, so the zip was downloaded by hand. |
| Downloaded | Oct 4, 2026; PHMSA had updated the file Sep 3, 2026 (`spills/README.md`, "What the data holds"). The file date on the Drive copy is 2026-08-31, which does not match PHMSA's Sep 3 update date. Not confirmed which is right; the README date is the only written record. |
| Personal data | The table includes the names of the people who filed each report. The scripts drop those columns. **Do not publish or paste the raw text file.** |
| Cite as | U.S. Department of Transportation, Pipeline and Hazardous Materials Safety Administration. Hazardous liquid accident data, January 2010 to present (accessed October 4, 2026). |

| File | Bytes | SHA-256 |
|---|---|---|
| `data\phmsa\accident_hazardous_liquid_jan2010_present.txt` | 18,154,021 | `7ba12d907f78e1d6509d0f60e6dddfe09c4a7ac6e9a6c67295f38b9f24f7c423` |
| `data\phmsa\Hazardous Liquid Accident PHMSA F7000 1 Rev 3-2021 Data fields.pdf` (PHMSA's field guide for the form; file date 2023-07-10, so it came inside the zip) | 670,087 | `779d8fe7c5e673993a5f927c5bc7f945c6efd98adf694e8184585980e8990504` |

### `outputs\phmsa_texas_accidents.gpkg` (made from the text file)

| Item | Detail |
|---|---|
| Path | `projects\code (do not edit)\outputs\phmsa_texas_accidents.gpkg` (ignored by Git). |
| Made by | `spills/phmsa_texas.py` from the text file above: onshore Texas accidents with coordinates (2,456 of 6,009 per `spills/README.md`), names dropped. File date 2026-10-04. |
| Read by | `analysis/h5_stage1_population.py` (`PHMSA`), `analysis/h5_stage2_test.py` (`PHMSA`), `spills/spills_since_2010.py`. |
| Origin | Found Nov 28, 2026: `spills/phmsa_texas.py --gdb <last year's GEOG 391 geodatabase>` run before the NADCON5 grids were installed (Oct 7) reproduces this file exactly. The default command (today's RRC lines and grids) gives the same 2,456 accidents and every column H5 reads; only `m_to_line` and `nearest_line_commodity` differ, and nothing reads them. The provenance JSON of the H5 rerun records its SHA-256. |
| Bytes | 1,241,088 |
| SHA-256 | `dd9e89813c756458cb71b6b02ec3356f97712bc6f68f0d851dbb6745d71918c8` |

### Spill lists made from PHMSA (derived, listed for completeness)

| File | Made by | Bytes | SHA-256 |
|---|---|---|---|
| `data\statewide\spills_right_of_way_since_2010.gpkg` (file date 2026-10-10) | `spills/spills_since_2010.py` | 135,168 | `5b896ec3a05cc292221f204aa72f189b976ba2b64fe0401596d26aa2a64b6040` |
| `data\starter\spills_right_of_way_since_mid2018.gpkg` (the 83 spills S001-S083; file date 2026-10-05) | `spills/figure_proposal.py` rules (not confirmed which script wrote this exact file) | 110,592 | `9457558291a73bc679a76857cf830ceed6ac59ac6f884614172f2dc201b7fdba` |
| `data\starter\spills_right_of_way_since_mid2018.csv` | same | 9,972 | `c3823e75ac5d6ff6ed0f70f721088134f807d09f74045545755dcd9ae33ce0f7` |

### PHMSA gas transmission and gathering incident reports (spill recurrence notebooks 05 to 07 only)

| Item | Detail |
|---|---|
| Source | PHMSA, "Gas Transmission and Gathering Incident Data - January 2010 to present", from the same PHMSA accident and incident data page. Downloaded by hand (file date 2026-10-30). Read only by `analysis/spill_recurrence/` notebooks 05, 06, 06b and 07. |

| File | Bytes | SHA-256 |
|---|---|---|
| `data\phmsa\incident_gas_transmission_gathering_jan2010_present\incident_gas_transmission_gathering_jan2010_present.txt` | 6,954,199 | `3dccc17a9c750afc7031e5333437eff325426c35d2d2fe90d3ba9b7f5fc2dc05` |
| `data\phmsa\incident_gas_transmission_gathering_jan2010_present\Gas Transmission and Gathering Incident PHMSA F7100.2 Rev 9-2023 Data fields.pdf` (PHMSA's field guide) | 613,271 | `7b44a4b598da94946f414d04398665c6af29c107273b43fe3bd609b9f666a9a7` |

## 3. EPA Level III ecoregions

| Item | Detail |
|---|---|
| Source | Earth Engine asset `EPA/Ecoregions/2013/L3` (`ASSET` in `zones/get_ecoregions.py`), clipped to Texas plus 2 km and saved once as a GeoPackage so every step uses the same map. Earth Engine's catalog page names the original publisher. We did not record the original EPA download page or a publication citation in the repo (not confirmed). |
| Downloaded | File date 2026-10-06 (statewide file). Exact run time not recorded. |
| Cite as | U.S. Environmental Protection Agency, Level III ecoregions of the conterminous United States (2013 release), as served in Google Earth Engine, `EPA/Ecoregions/2013/L3`.  The publisher's own citation is on the Earth Engine catalog page. |

| File | Bytes | SHA-256 |
|---|---|---|
| `data\statewide\ecoregions_epa_l3_texas.gpkg` | 3,723,264 | `793859528026dfbb6458812914f9bcdb52f74d16630149683efc8639aef9f470` |
| `data\starter\ecoregions.gpkg` (practice copy, file date 2026-10-05; origin **not recorded**) | 3,559,424 | `6b3e10937dc978fbec5d6817c682a9fc10ec5cd086ba3dc4e961dd1524956306` |

## 4. CDC/ATSDR Social Vulnerability Index (SVI) 2022 and census tracts

| Item | Detail |
|---|---|
| Source of `Texas.csv` | CDC/ATSDR Social Vulnerability Index 2022 database, Texas (tracts). The reference list gives https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html (Notes folder, `Modern_references_2026-10-09.md` line 278). No script downloads it, and no log records the exact file name or click path (not confirmed). |
| Source of `tl_2022_48_tract.zip` | Census TIGER/Line 2022 tract shapefile for Texas (state FIPS 48), named in the docstring of `analysis/spill_svi.py`. The download URL is **not recorded** (no code or log). |
| Downloaded | File date 2026-10-09 for both. Exact download date not recorded. |
| Used by | `main()` in `analysis/spill_svi.py`, and `analysis/every_pipeline_record.py --vulnerability`. |
| Cite as | Centers for Disease Control and Prevention / Agency for Toxic Substances and Disease Registry / Geospatial Research, Analysis, and Services Program. CDC/ATSDR Social Vulnerability Index 2022 Database, Texas. And: U.S. Census Bureau, TIGER/Line Shapefiles 2022, Census Tracts, Texas. |

| File | Bytes | SHA-256 |
|---|---|---|
| `data\svi\Texas.csv` | 4,982,505 | `e6255bb896298afcbb4121eb1301be0c63df8de0efc0986189402db4d5bea22a` |
| `data\svi\tl_2022_48_tract.zip` | 32,645,247 | `51412c41e194ceec533d2ef7ea79991afbae06fa14d182895bc57206cad9561d` |

## 5. NLCD land cover (read inside Earth Engine, not downloaded)

| Item | Detail |
|---|---|
| Land cover in the current results | **NLCD 2021**, Earth Engine asset `USGS/NLCD_RELEASES/2021_REL/NLCD` (`nlcd()` in `extract/part2.py`): one map for every spring. The census (`wall_*`), sample (`sample_v1_*`) and spill (`spills_v1*`, `spills_2010*`) exports were made Oct 7-14 under this rule, and their file names have no `annual_lc_` prefix. This is inferred from the file dates (Oct 7-14, before the D46 queue started on Oct 14 at 10:37 CDT, `outputs\results\annual_lc\queue_log.txt`) and from the `run_wall_to_wall.py` docstring ("--land-cover nlcd2021 ... under the old names"). The loader `every_pipeline_record.exports()` reads only `wall_*_wall_20XX.csv`. No run log states the land-cover year of each export in plain words (not confirmed beyond that). |
| Annual NLCD (plan D46, Oct 14, 2026) | USGS Annual NLCD Collection 1, 30 m, asset `projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER` (`ANNUAL_NLCD` in `part2.py`), years 1985-2025 (`FIRST_MAP, LAST_MAP`). The `annual_lc_*` exports used it. **No current result reads them** (`outputs\geog392_zone_stats\MOVED_OFF_DRIVE.txt`, Nov 9). They are archived off Drive (section 11). |
| Spill-site land cover | `zones/site_landcover.py` uses NLCD surveys from before each spill's date (its module docstring). |
| Download date | None: read live in Earth Engine. |
| Cite as | For NLCD 2021 the repo records no citation (not confirmed). For Annual NLCD: U.S. Geological Survey (2025). Annual NLCD (National Land Cover Database): The next generation of land cover mapping (USGS Fact Sheet 2025-3001). https://doi.org/10.3133/fs20253001 |

## 6. Methane sources

| Source | Where it came from | Local file | Bytes | SHA-256 |
|---|---|---|---|---|
| Carbon Mapper plumes, CH4, Texas box (-106.7, 25.8, -93.5, 36.6) | Carbon Mapper API `https://api.carbonmapper.org/api/v1/catalog/plumes/annotated` (`API` in `analysis/methane_plumes.py`; `analysis/methane_three_sources.py` reads the cache). Noncommercial use only; credit "Data by Carbon Mapper®". File date 2026-10-09. Download time not recorded. | `data\carbonmapper\plumes_texas_ch4.csv` | 1,520,274 | `4bc8105e3a6f2cd6f73f0ae8ae41233dec62f6d1c1b5b835bf600d6de156d980` |
| Carbon Mapper plume pixel sizes | Same API, plume images read through GDAL (`pixel_m()` in `analysis/carbonmapper_pixel_size.py`). File date 2026-10-10. | `data\carbonmapper\plume_pixel_size.csv` | 514,780 | `07614186a15b02493efe31828f803635564fe5c481a2349ab634bd23617bf9e8` |
| NASA EMIT L2B methane plume complexes (table) | NASA Earthdata (CMR concept `C3242707413-LPCLOUD`, `EMIT_PLM` in `methane_three_sources.py`) through the `earthaccess` package (`emit_l2b()`). The table was built from the JSON files below. File date 2026-10-10. | `data\emit_plumes\emit_l2b_ch4plm_texas.csv` | 25,173 | `69f6395646d144e5078e7cbade6bba74a4081fe8cb0a28d9fd430d1f34b4ed58` |
| EMIT plume metadata JSON | Same source, one `EMIT_L2B_CH4PLMMETA_*.json` per plume complex. 196 files in `data\emit_plumes\`, 2,433,083 bytes in all. Not hashed one by one. Combined fingerprint (SHA-256 of the sorted file names and each file's own SHA-256): `fe4193f16aa632cec0afc89d064e7681569387c573d3d812a611a242eef28c86`. | `data\emit_plumes\*.json` | 2,433,083 | see left |
| Google/JPL MAPL-EMIT plumes | Earth Engine asset `projects/climate-and-sustainability/assets/ghg/emit/mapl_emit_plumes_v1_0` (`MAPL` in `methane_three_sources.py`). File date 2026-10-10. | `data\emit_plumes\mapl_emit_texas.csv` | 202,746 | `fc54bc74933a086ff9604ac2bb56486486684b79a53f3f97fb014e8b46014d39` |
| EPA GHGRP Subpart W facilities (gas plants, compressor stations), Texas | EPA Envirofacts, `https://data.epa.gov/efservice/pub_dim_facility/state/TX/year/{year}/reported_subparts/CONTAINING/W/JSON` (`facilities()` in `analysis/methane_questions.py`, which also sets the cache path). File date 2026-10-10. | `data\epa_ghgrp\subpart_w_facilities_tx.csv` | 33,365 | `7f16b8cf93787497db6f14ad9be911940f0bfa06e3abb9f5ad18247a188a3877` |

Cite as:

- Carbon Mapper: Duren, R., et al. (2025). The Carbon Mapper emissions monitoring system. *Atmospheric Measurement Techniques*, 18(22), 6933-6958. https://doi.org/10.5194/amt-18-6933-2025. Credit line: "Data by Carbon Mapper®".
- EMIT: Green, R., et al. (2023). *EMIT L2B Estimated Methane Plume Complexes 60 m V001* [Data set]. NASA Land Processes DAAC. https://doi.org/10.5067/EMIT/EMITL2BCH4PLM.001
- MAPL-EMIT: Batchu et al. (2026), PNAS (arXiv 2604.10094), as named in `methane_three_sources.py` (module docstring, line 8). Full reference not confirmed in the repo.
- EPA GHGRP: U.S. EPA, Greenhouse Gas Reporting Program, Subpart W facility list via Envirofacts. Accessed on a date not recorded (not confirmed).

## 7. Oil and gas wells near the plumes

| Item | Detail |
|---|---|
| Source | RRC public map service, `https://gis.rrc.texas.gov/server/rest/services/rrc_public/RRC_Public_Viewer_Srvs/MapServer/1` (`LAYER` in `analysis/wells_near_plumes.py`). The script queries 2 km tiles (0.02 degrees) near the plumes, so this is not the full state well list. |
| Downloaded | File date 2026-10-10. Exact time not recorded. |
| Cite as | Railroad Commission of Texas. RRC Public Viewer, oil and gas wells (map service layer 1). Accessed October 10, 2026 (file date; not confirmed). |

| File | Bytes | SHA-256 |
|---|---|---|
| `data\rrc_wells\wells_near_plumes.gpkg` | 22,646,784 | `3c4399b4d10fea8c0c6807f663bbb970294a9e54a4d0faeb5ddd7223a0477073` |

## 8. NAIP aerial photos (read inside Earth Engine, not downloaded)

| Item | Detail |
|---|---|
| Source | Earth Engine collection `USDA/NAIP/DOQQ`, 0.6-1 m, years 2008-2023 (`extract/run_naip_spills.py`, module docstring and `NAIP`). A second reference to a NAIP service is in the `naip` entry in `discovery/catalog.py` (not confirmed what it is used for beyond the catalog listing). |
| Used for | Spill-site photos and the clearing-width calibration (`outputs\results\clearing_calibration`). |
| Download date | None: measured in the cloud. Job names `naip_spills_<year>` appear in `extract\jobs_log.csv`; the 29 exported tables were archived off Drive on Nov 9 (section 11). |
| Cite as | U.S. Department of Agriculture, Farm Service Agency. National Agriculture Imagery Program (NAIP), as served in Google Earth Engine (`USDA/NAIP/DOQQ`). |

## 9. Soils (used)

| Item | Detail |
|---|---|
| Source | OpenLandMap USDA topsoil texture class at 0 cm, Earth Engine asset `OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02`, band `b0` (`fixed_image()` in `extract/part2.py`, docstring "Hengl 2018"). It is the `soil_texture` column in the fixed-values export, and the spill matching requires the same soil texture class (`analysis/spills.py` docstring, step 2). |
| Download date | None: read live in Earth Engine. |
| Cite as | Hengl, T. (2018). Soil texture classes (USDA system) for the world at 250 m, OpenLandMap. Full reference not recorded in the repo (not confirmed); check the Earth Engine catalog page. |
| Not used | No soil survey file (gSSURGO, SSURGO) is in the data folder or read by any script. |

## 10. Other inputs read inside Earth Engine (no local copy)

| Input | Asset | Where in code |
|---|---|---|
| Sentinel-2 surface reflectance, harmonized | `COPERNICUS/S2_SR_HARMONIZED` | `S2` in `extract/part2.py` |
| Landsat 5, 7, 8, 9 Collection 2 Level 2 | `LANDSAT/LT05/C02/T1_L2`, `LE07`, `LC08`, `LC09` | `LANDSAT_SR` in `extract/part2.py` |
| Terrain: USGS 3DEP 10 m | `USGS/3DEP/10m_collection` | `fixed_image()` in `part2.py` |
| Drainage and wetness: MERIT Hydro | `MERIT/Hydro/v1_0_1` | `fixed_image()` in `part2.py` |
| Drought: gridMET | `GRIDMET/DROUGHT` | `drought_values()` in `part2.py` |
| Texas boundary for clipping ecoregions | `TIGER/2018/States` | `zones/get_ecoregions.py` |

Sources and citations for these (Drusch et al. 2012, Gorelick et al. 2017, Yamazaki et al. 2019 and others) are in `Notes\Group 10 project\Modern_references_2026-10-09.md`.

## 11. Earth Engine measurements (our own raw exports, not downloads)

The Earth Engine exports are the measurements everything else is built from.

- Folder: `projects\outputs\geog392_zone_stats\`. The folder held 722 files (22.7 GB) on the morning of Nov 9 (EE_RUNS.md). The jobs wrote to a Drive folder named `geog392_zone_stats`.
- **Nov 9, 2026: 169 old exports were moved off Drive** (3.79 GB: `annual_lc_wall_*` 116, `annual_lc_spills_*` 21, `naip_spills_*` 29, `test_*` 3). Nothing current reads them. The copies are in `~/.geog392/ee_exports_archive\<group>\`. Each was checked against its Drive file by SHA-256 and is listed with its checksum in `~/.geog392/ee_exports_archive\MANIFEST.csv`. There is no second copy yet (`MOVED_OFF_DRIVE.txt`). 555 files remain on Drive. The NAIP photo tables of section 8 are among the archived files.
- **`extract\jobs_log.csv` is the Earth Engine job log.** It lists each job's name, state and EECU-hours: 1,211 rows, the last submitted 2026-10-18. It is in the repo folder but **ignored by Git** (`.gitignore`), so a clone does not have it.
- The files that remain on Drive are not hashed here: they are outputs of our own jobs, not outside sources. `outputs\results\data_look_2026-11-08\MANIFEST.csv` lists 99 of the census exports with checksums. No full checksum list for the rest is confirmed to exist.
- The Oct 22 `wall_v3_*` zone uploads (v3 census zones) are **incomplete**: 184 of 252 upload tasks failed on Nov 1 with "Task too old" (EE_RUNS.md). No current result uses the v3 zones.

## 12. Other placebo input (downloaded, not used by any current result)

| Item | Detail |
|---|---|
| Source | HIFLD "Electric Power Transmission Lines", archived copy on Source Cooperative, https://source.coop/seerai/hifld (`data\placebo\hifld_transmission_lines\SOURCE.txt`). HIFLD Open closed in Aug-Sep 2025; this is SeerAI's archive of the last public copy. |
| Downloaded | 2026-11-07 21:04:49 -06:00 with `curl`, approved by the project lead that day. Source last-modified 2025-11-17. |
| Used | Downloaded for a fake-corridor test that was not run (`data\README - what's in here.txt`). Nothing reads it. |
| Rows | 94,619 lines for the whole US. |

| File | Bytes | SHA-256 |
|---|---|---|
| `data\placebo\hifld_transmission_lines\transmission-lines.parquet` | 43,924,569 | `3f2726df7e505c60d5e197f37f9ff3e50e7be9ca09f8159b91690dc08fcdc860` (matches SOURCE.txt) |

## 13. Inputs added Nov 18-24

Checksums recorded Nov 28, 2026 from the copies the Nov 20-24 runs read. File dates are the copies' dates; the exact
download times are not recorded.

| Input | Source | Used by | File (where the default looks), bytes, SHA-256 |
|---|---|---|---|
| American Community Survey 2018-2022 5-year, tables B19013 and B25077 (table-based summary files) | U.S. Census Bureau | `analysis/people/people_analysis.py` | `data\acs\acsdt5y2022-b19013.dat`, 17,952,276, `54dc9c5f15146d861080919372c1dde3f8b51c7bc3f8c175d97b60f2d1c6b85b`; `data\acs\acsdt5y2022-b25077.dat`, 18,533,040, `9283114ae7bb7f961b21195a040b6c892ddfac5a94864312ba962ea369f86631` (file dates 2026-11-20) |
| TxGIO StratMap Land Parcels 2026: outlines and appraisal values (CC0) | Texas Geographic Information Office | `analysis/people/` | Built by `prep/people_inputs.py parcels` and `values` from the statewide file `stratmap26-landparcels_48_lp.zip`, 2,714,287,962 bytes, `658e715e9fa50ff2f30fc1bf3d94d0da888baa5ef55a9dd42a6584be7525f04e` (server date 2026-10-06; collection acquired 2026-09-25, published 2026-10-01). Each build writes a `.sources.json` beside its output |
| National Flood Hazard Layer, flood hazard zones (S_FLD_HAZ_AR), Texas | FEMA (public NFHL map service, layer 28) | `analysis/people/people_homes.py` | Built by `prep/people_inputs.py flood`. The service is live and changes; the Nov 27 rebuild read the release stamped "Published 20261021" (236,879 polygons). The copy the Nov 20 run used (212,886 polygons) came from an earlier release that cannot be named; flood class at measured segments agrees for 99.5% |
| Public school locations 2023-24 | NCES EDGE (`EDGE_GEOCODE_PUBLICSCH_2324.zip`) | `analysis/people/people_homes.py` | `data\schools\EDGE_GEOCODE_PUBLICSCH_2324.zip`, 30,281,920, `7542cfed5345c73b57c70afa4fed54bfb911d7259a73fc3f5440301d6db96043` (file date 2026-11-20) |
| TIGER/Line 2020 census blocks for Texas | U.S. Census Bureau, https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_48_tabblock20.zip (the server's size matches) | `analysis/people/people_homes.py` (`GEOG392_BLOCKS`) | `data\census\tl_2020_48_tabblock20.zip`, 746,348,959, `c0e71f4bf463c2126e8fc3635eadc1465235e19c7fa45468606e3bcdfa989205` (file date 2026-11-20) |
| Countries, 1:110m, version 5.1.1 | Natural Earth (public domain), https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip (zip SHA-256 `0f243aeac8ac6cf26f0417285b0bd33ac47f1b5bdb719fd3e0df37d03ea37110`; every member matches the copy used). The `GEOG392_COUNTRIES` default expects a GeoJSON; point it at the `.shp` otherwise | `publish/storymap/make_cover_network.py` (`GEOG392_COUNTRIES`) | `ne_110m_admin_0_countries.shp`, 180,924, `08e341606e8391e458c3f08deb312de664b56bfae376064c5aa0aee6681a5f55`; `.dbf`, 531,808, `1fee677cd4e03b367876e03861eb10197e4022a846bf92060e0313432863785b` |
| 3DEP lidar (DSM, DTM and point clouds), Copernicus DEM GLO-90, NAIP | Microsoft Planetary Computer | `publish/storymap/`, `publish/imagery/` | Read live by the scripts (no local copy) |
| 1991-2020 climate normals | PRISM, read in Earth Engine | `analysis/greener_hexagons/` | Read live in Earth Engine |

## Gaps (what is not confirmed)

1. (Settled Nov 28 for every use in the repo: `spills/phmsa_texas.py` on the PHMSA text file gives the same 2,456 reports, points and 20 of 22 columns; `m_to_line` and `nearest_line_commodity` differ because the saved copy was measured against last year's GEOG 391 lines (the pre-Oct 21 default, now `--gdb`). H5 reads neither, and H5 stage 1 on the rebuilt file is byte-identical.)
2. PHMSA text file: the README says downloaded Oct 4 and updated Sep 3, but the file date is Aug 31. Not confirmed which is right.
3. `data\starter\pipelines_central_great_plains.gpkg` and `data\starter\ecoregions.gpkg`: origin not recorded.
4. `data\starter\spills_right_of_way_since_mid2018.*`: which script wrote the exact file is not confirmed.
5. CDC SVI `Texas.csv` and TIGER `tl_2022_48_tract.zip`: download date and exact URL not recorded (only the reference list gives the CDC page).
6. Ecoregions: the publisher's own citation and the original EPA page are not recorded in the repo.
7. Carbon Mapper, EMIT, MAPL-EMIT, EPA GHGRP and RRC wells: the exact download time is not recorded (file dates only). The MAPL-EMIT full reference and the GHGRP access date are not confirmed.
8. Soils: the full Hengl 2018 reference is not recorded.
9. RRC county zips: the manifest has their checksums, but where the zips are now is not confirmed.
10. Earth Engine exports on Drive (555 files): no full checksum list is confirmed to exist. The 169 archived files have one (`ee_exports_archive\MANIFEST.csv`).
11. NLCD 2021 has no citation recorded in the repo, and the land-cover year of each export is inferred from file dates and names, not from a run log.
