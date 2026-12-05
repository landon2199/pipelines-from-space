# Pipelines from Space

**Can satellites see the land along every pipeline in Texas, and what happens at reported spill sites?**

[![tests](https://github.com/landon2199/pipelines-from-space/actions/workflows/tests.yml/badge.svg)](https://github.com/landon2199/pipelines-from-space/actions/workflows/tests.yml)
[![code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![results: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

![Map of Texas in 10 km hexagons: red where land within 50 m of pipelines is less green than matched land nearby, blue where it is greener; strongest in South Texas, along the Edwards Plateau and in East Texas](docs/images/hero_map.png)

Every mapped Texas Railroad Commission pipeline (586,000 km) was cut into 1 km segments. For each segment, the
greenness (NDVI) of the land within 50 m of the pipe is compared with similar land 500 to 1,000 m away that has no
pipeline nearby, in every spring from 2008 to 2026: Landsat for 2008 to 2017, Sentinel-2 for 2018 to 2026, measured in
Google Earth Engine and analysed in Python.

GEOG 392/676 GIS Programming, Group 10, Texas A&M University, fall 2026. Repository author: Landon Melesky.

## Key results

| | Result |
|---|---|
| **Statewide** | Land within 50 m of a pipeline is **1.76% less green** than matched land nearby (95% interval 1.61 to 1.94), per km of corridor ground, springs 2018-2026, on 292,989 measured segments |
| **Every spring** | Less green in **19 of 19 springs**, 2008-2026 |
| **By region** | From 0.75% (Texas Blackland Prairies) to **5.48%** (Southern Texas Plains) |
| **Shared corridors** | Where several pipelines share a corridor the gap is about twice that of a lone pipe (2.81% against 1.32%) |
| **Spill sites** | At the 18 spill sites on natural land that could be tested in Sentinel-2 (of 82 spill events in 2018-2026), greenness fell more than at matched spots on the same pipeline in the first spring after: 9.6% for the typical site (median), 19.4% on average (an association: clean-up and digging change the ground too). Adding satellite data did not clearly improve a model that predicts where spills happen |

These are first results from a student project. They describe associations, not causes: a greenness gap is not
evidence of a leak. The intervals resample whole pipeline systems or 25 km blocks of ground, whichever is wider,
because nearby pieces of pipe are not independent. Segments in crowded oilfields with no clean comparison land, and
pieces under 1 km, are only sampled (about half of the mapped pipe is measured in full).

<p>
<img src="docs/images/every_spring.png" alt="Bar chart: the strip beside the pipe is 1.2% to 2.7% less green than nearby land in every spring from 2008 to 2026" width="49%">
<img src="docs/images/ecoregions.png" alt="Dot chart with 95% intervals: the gap by ecoregion, largest in the Southern Texas Plains, Chihuahuan Deserts and Edwards Plateau" width="49%">
</p>

## How it works

```mermaid
flowchart LR
    A["Railroad Commission<br>pipelines"] --> B["1 km segments<br>band 0-50 m<br>comparison ring 500-1,000 m"]
    B --> C["Earth Engine<br>spring median images<br>2008-2026"]
    C --> D["NDVI gap per segment<br>same land cover only"]
    D --> E["Statewide and regional gap<br>bootstrap by pipeline system"]
    D --> F["Hot spots, land cover,<br>shared corridors"]
    G["PHMSA spill reports"] --> H["Spill site vs.<br>matched spots"]
    C --> H
    E --> I["GIS database,<br>web map, StoryMap"]
```

1. **Zones** (`prep/`, `zones/`): the statewide pipeline layer is cut into 1 km segments with stable IDs, each with
   rings beside the pipe (0-50, 50-100, 100-250, 250-500 m) and a comparison ring 500-1,000 m away with no pipeline
   within 500 m.
2. **Measure** (`extract/`): Google Earth Engine makes one median image per spring and records each zone's mean NDVI
   by land-cover class, so a ring is only compared with the same kind of land.
3. **Analyse** (`analysis/`): each segment's gap is its median over springs; the statewide figure is a weighted median
   that counts shared corridor ground once; intervals come from cluster bootstraps. The test rules for the spill
   hypotheses were frozen before the results were read (`audit/freeze/`).
4. **Publish** (`publish/`): one GIS database, a MapLibre web map, an ArcGIS StoryMap and dashboard, and the
   presentation figures and imagery.

## Try it in five minutes

No Earth Engine account and no project data needed:

```
git clone https://github.com/landon2199/pipelines-from-space.git
cd pipelines-from-space
python -m venv .venv
.venv\Scripts\activate          # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
python publish/charts/readme_figures.py --out my_figures
```

The tests run on small fixtures and on the public result files in [`release-data/`](release-data/README.md)
(statewide and ecoregion tables, every spring, 10 km hexagons, counties, spill events). The last command redraws the
map and charts above from those files. To explore the results on a map, see [`publish/webmap/`](publish/webmap/README.md).

## What is in the repository

| Folder | What it holds |
|---|---|
| `prep/` | Download the Railroad Commission county pipeline files and merge them into one statewide layer |
| `zones/` | 1 km segments with stable IDs, the bands and comparison rings, the statewide sample, spill sites, Earth Engine upload |
| `extract/` | The Earth Engine measurements, spring by spring |
| `analysis/` | Corridor and spill statistics with 95% intervals, hot spots, land cover, people near pipelines, explorations |
| `analysis/spill_recurrence/` | Side study of PHMSA spill reports: corrosion models, Knox test, where spills recur (notebooks, figures, tables) |
| `leaks/` | PHMSA spill reports matched to the pipeline layer |
| `agent/` | An MCP server whose checked tools answer questions about the results, and a local "ask the map" dashboard |
| `geoai/` | GeoAI prototypes, such as finding the cleared right-of-way in aerial photos with SAM 2 |
| `discovery/` | Look-alike places with Google's Satellite Embedding, and structured reading of spill narratives |
| `publish/` | The GIS database, web map, StoryMap and dashboard builders, presentation charts and imagery |
| `release-data/` | Small public result files (CC BY 4.0) |
| `common/` | Shared helpers: project folder setting, weighted medians and bootstraps, ring labels |
| `tests/` | Fixtures and tests that pin the shared helpers, the headline numbers and the release data |
| `audit/` | The audit of an earlier (2025) version of this analysis, and the frozen test rules with their SHA-256 |
| `legacy-2025/` | The 2025 Earth Engine script and notebook, kept for comparison |

## Requirements

Python 3.12 or newer. The core packages are `earthengine-api`, `pandas`, `numpy`, `geopandas`, `pyogrio`, `shapely`,
`pyproj`, `pyarrow`, `matplotlib`, `scipy`, `scikit-learn`, `statsmodels` and `rasterio`. The full list, grouped by
the part that needs it, is in [`requirements.txt`](requirements.txt); the exact versions used are in
[`requirements-lock.txt`](requirements-lock.txt) and [`environment-geog392-geoai.yml`](environment-geog392-geoai.yml).
The tests are set to run on Windows and Linux on every push (GitHub Actions).

Some parts need software that pip does not install:

- **Google Earth Engine** account and a Google Cloud project, for `extract/` and the upload steps.
- **ArcGIS Pro** (`arcpy`, `arcgis`), for the optional ArcGIS steps and the StoryMap scripts.
- **PDAL** (conda-forge), for the 3D lidar scene.
- **samgeo** (segment-geospatial), in its own environment, for `geoai/`.

## Running the analysis

Raw downloads and large outputs are not in the repository. The scripts read and write one **project folder** that holds
`data/` and `outputs/`. Tell the scripts where it is:

```
python -m common.config --set "path/to/your/projects"
python -m common.config
```

(or set the `GEOG392_PROJECT` environment variable). To use your own Earth Engine project, set `GEOG392_EE_PROJECT`
(the Code Editor scripts `extract/view_in_code_editor.js` and `legacy-2025/` name the project inside the file).

- [`RAW_INPUTS.md`](RAW_INPUTS.md) gives each raw file's source and checksum.
- [`RUN_ORDER.md`](RUN_ORDER.md) gives the order to run the scripts in. There is no single run-all script. On Nov 28, 2026 every
  step except the Earth Engine exports (run once, in October) was rerun from this repository on a clean slate and
  compared with the saved results: the zones, the census and headline, the spill tests H2-H5, the Project database,
  the later analyses, the people analysis and the StoryMap figures all rebuild, and RUN_ORDER.md explains each
  difference. The RRC pipeline lines change twice a week, so the saved Oct 6 copy is the recorded starting point.
- The map data (step 5.1, `publish/map_data.py`) and the Project database built from it (step 5.2,
  `publish/project_database.py`) are rebuilt from saved results, with no Earth Engine work. On Nov 27, 2026 the map
  data script was run from this repository against the project data: all six layers matched the dataset the project
  used, row for row and value for value.
- The three outside inputs of the people analysis (`analysis/people/`) are rebuilt from public downloads by
  `prep/people_inputs.py` (`parcels`, `values`, `flood`): parcel outlines and appraisal values from the TxGIO StratMap
  Land Parcels 2026 statewide file (CC0), and flood zones from FEMA's public National Flood Hazard Layer service for
  Texas. Owner and mailing fields are never read. Statewide it needs about 11 GB of downloads, about 90 minutes (mostly
  FEMA's server) and at most 28 GB of disk, so point `--raw` and `--out` at a folder that is not synced to the cloud.
  If TxGIO's server refuses the script, it prints the file's address: download it in a browser and rerun with
  `--no-download`. Checked on Nov 27, 2026 against the copies used for the Nov 20 results: parcel values identical in
  all 14,279,876 rows; outlines 99.9% identical; the flood class the people scripts give each of the 296,191 measured segments differs at 6 (FEMA's
  service has changed since; at the segment midpoints alone 99.5% agree). `GEOG392_PARCELS`, `GEOG392_PARCEL_VALUES` and `GEOG392_FLOOD` point the people scripts
  at the three files. Where several parcels are stacked with identical outlines, the midpoint keeps the one with the
  smallest (county, prop_id) (fixed Nov 28, 2026; the Nov 20 run kept whichever the join returned first). On Nov 28 the
  whole people chain was rerun: the old script on the Nov 20 inputs gives all 29 saved files; with the fix, the parcel
  picked changes at 7,538 midpoints and only the land-value tests move (for example lowest minus highest fifth, same
  pipeline system and ecoregion, +0.43 [-0.51, +1.27] became +0.32 [-0.55, +1.23]; every land-value interval still
  includes zero); two builds from the public inputs are identical and give the same numbers. `GEOG392_BLOCKS` (2020 census blocks)
  and `GEOG392_COUNTRIES` (Natural Earth countries, for one map) can point to those downloads.
- Two parts of the spill recurrence study need the larger v3 zones; see its
  [README](analysis/spill_recurrence/README.md).
- The scripts in `publish/storymap/` update specific ArcGIS Online items owned by the author. To use them with your own items, set `GEOG392_WEBMAP_ID`, `GEOG392_WEBSCENE_ID`, `GEOG392_DASHBOARD_ID` and `GEOG392_PORTAL_URL` (the defaults are the author's items). The story text itself is not in the repository.
- The web map page's data files are built by `publish/webmap/build_data.py` from the Project database; see its
  [README](publish/webmap/README.md).
- The presentation charts (`publish/charts/`), the GIS Day imagery (`publish/imagery/`), the hexagon hot spots
  (`analysis/hexagon_hot_spots.py`), the land-cover class test (`analysis/landcover_*.py`), the Oct 25 exploration
  (`analysis/exploration/`) and the two index explorations (`analysis/indices_*.py`) are all in RUN_ORDER.md.
- Two inputs were gathered or typed by hand, so no code can rebuild them; they are kept as recorded files with their
  sources in [`analysis/exploration/inputs/`](analysis/exploration/inputs/README.md): pipeline in-service dates
  (with a source link per row) and observations typed after looking at aerial photos.

### Reproducibility

The 95% intervals come from bootstraps (`common/stats.py`) and the spill tests from reshuffles, with fixed seeds set
by the calling scripts. A fixed seed gives the same interval only if rows arrive in the same order; point estimates do not depend
on the seed. `audit/freeze/` holds the test rules that were frozen before the results were read, with their SHA-256.

This repository is a release copy of the development repository. Some comments and run notes mention working documents
(plans and audit logs) that are not included. The scripts added last (`publish/storymap/`, `analysis/people/`,
`analysis/greener_hexagons/`, `analysis/emerging_hot_spots.py`) had their file paths made portable for this release and
were rerun on the data on Nov 28, 2026 (below).

**Checked against the saved results on Nov 27, 2026.** Every number and figure in the GIS Day talk (Nov 17, 2026)
was traced to its source, and each script behind them was rerun from this repository and compared with the saved
output (each script's docstring and RUN_ORDER.md give the details):

- the map data (all six layers equal), `headline_D50/sharing.csv` (equal), the web map files (equal content; only file
  spacing differs);
- the hexagon hot spots (444 hot and 141 cold hexagons and every sensitivity count equal; pinned by a test that runs
  on `release-data/`);
- the land-cover class table and test (equal), the presentation chart values and images (equal);
- the Oct 25 exploration, sections A to E, H and I (every computed table equal, including the reweighted 1.69% and
  the census-tract poverty and age estimates);
- both index explorations (equal, except two covariate columns of one file that depend on a spill table corrected after
  that run; the earlier table reproduces them);
- the GIS Day imagery (the lidar profile equal from Planetary Computer; the Sentinel-2 and aerial photo panels equal
  through Earth Engine, `--source ee`, and close through the no-account Planetary Computer route).

**Rerun on a clean slate on Nov 28, 2026.** Everything after the Earth Engine exports was rebuilt in empty sandbox
folders from the raw inputs and the saved exports, in the order of RUN_ORDER.md:

- zones: all 11 ecoregion files identical, so every segment and zone ID matches the exports; the sample, the
  supplement and the spill sites identical;
- the census table (296,191 segments, byte-identical) and the headline, 1.76% [1.61, 1.94] on 292,989 segments;
- the spill tests H2 to H5, spill events, series and detectors: every computed file identical, H5's frozen hashes
  pass;
- the Project database, the hot spots by spring, emerging hot spots, greener hexagons, the MCP server tables and
  the StoryMap figures: identical, except that the 3D scene's point thinning is not repeatable (about 0.01% of
  points) and the Texas hill shading differs slightly;
- the people analysis: the Nov 20 files are reproduced, and the stacked-parcel fix changes only the land-value
  tests, none of which finds a difference before or after;
- a fresh conda environment from `environment-geog392-geoai.yml` passes the tests.

Hand-made inputs that no code can rebuild are kept as recorded files: pipeline in-service dates and photo
observations (`analysis/exploration/inputs/`), the photo check answers (`discovery/inputs/`) and the frozen test
rules (`audit/freeze/`).

## AI use

Claude (Anthropic), used through Claude Code, helped write, test and document the code in this repository. Landon
Melesky led the project and made the method decisions.

## License

Code is released under the [MIT License](LICENSE). Figures and result tables are released under
[CC BY 4.0](LICENSE-DATA.md). Source data keep their own terms.

## Data credits

- Pipelines and wells: Railroad Commission of Texas. Spill reports: PHMSA, U.S. Department of Transportation.
- Imagery and terrain: Contains modified Copernicus Sentinel data 2018-2026; Copernicus DEM; USGS Landsat and 3DEP;
  USDA NAIP; Google Satellite Embedding; Microsoft Planetary Computer (access).
- Land, soil, water and climate: EPA Level III ecoregions; NLCD and Annual NLCD (MRLC/USGS); OpenLandMap soil texture;
  MERIT Hydro; JRC Global Surface Water; PRISM (Oregon State University); gridMET.
- Methane: Carbon Mapper ("Data by Carbon Mapper(R)", used under Carbon Mapper's terms of use); NASA EMIT and
  MAPL-EMIT; EPA Greenhouse Gas Reporting Program.
- People and places: U.S. Census Bureau (TIGER/Line, American Community Survey); CDC/ATSDR Social Vulnerability Index
  2022; FEMA National Flood Hazard Layer; NCES school locations; HIFLD; TxGIO StratMap land parcels; Natural Earth.
- Basemaps in the web map and dashboard: OpenFreeMap and OpenStreetMap contributors; Esri.

Each source keeps its own terms. No source imagery or raw download is redistributed here.
