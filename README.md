# Pipelines from Space

**Can satellites see the land along every pipeline in Texas, and what happens at reported spill sites?**

[![tests](https://github.com/landon2199/pipelines-from-space/actions/workflows/tests.yml/badge.svg)](https://github.com/landon2199/pipelines-from-space/actions/workflows/tests.yml)
[![code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![results: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

![Map of Texas in 10 km hexagons: red where land within 50 m of pipelines is less green than matched land nearby, blue where it is greener; strongest in South Texas, along the Edwards Plateau and in East Texas](docs/images/hero_map.png)

The Texas Railroad Commission's mapped pipelines (586,000 km) were cut into 1 km segments. For each segment, the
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
| **Spill sites** | At the 18 spill sites on natural land that could be tested in Sentinel-2 (of 82 spill events in 2018-2026), greenness fell more than at matched spots on the same pipeline the spring after: **9.6%** at the typical site, 19.4% on average. Clean-up and digging change the ground too, so this is an association. Satellite data did not clearly improve a model that predicts where spills happen |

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

```shell
git clone https://github.com/landon2199/pipelines-from-space.git
cd pipelines-from-space
python -m venv .venv
.venv\Scripts\activate          # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
python publish/charts/readme_figures.py --out my_figures
```

On Windows, if PowerShell says running scripts is disabled when you activate, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that window first (it lasts only until the window
closes).

The tests run on small fixtures and on the public result files in [`release-data/`](release-data/README.md)
(statewide and ecoregion tables, every spring, 10 km hexagons, counties, spill events). The last command redraws the
map and charts above from those files. To explore the results on a map, see [`publish/webmap/`](publish/webmap/README.md).

## What is in the repository

**The main steps, in order**

| Step | Folder | What it does |
|---|---|---|
| 1 | `prep/` | Downloads the Railroad Commission's county pipeline files and merges them into one statewide layer |
| 2 | `zones/` | Cuts every line into 1 km segments, draws the strips beside the pipe and the comparison ring, and places the spill sites |
| 3 | `extract/` | Measures greenness in Google Earth Engine, one image per spring (needs an Earth Engine account) |
| 4 | `analysis/` | Turns the measurements into results: the headline, the spill tests, hot spots and checks. Start with its [guide](analysis/README.md) |
| 5 | `publish/` | Builds the GIS database, the web map, the StoryMap and dashboard, and the charts and imagery |

`spills/` prepares the PHMSA spill reports that steps 2 and 4 use.

**Extras**

| Folder | What it holds |
|---|---|
| `agent/` | Ask questions about the results in plain English: an MCP server with checked tools, and a local dashboard |
| `discovery/` | Look-alike places with Google's Satellite Embedding, and structured reading of spill report narratives |
| `geoai/` | A prototype that finds the cleared right-of-way in aerial photos with AI (SAM 2) |
| `legacy-2025/` | Last year's version of this project, kept for comparison |
| `audit/` | The audit of last year's analysis, and the spill test rules frozen before the results were read |

**Support**

| Folder | What it holds |
|---|---|
| `common/` | Shared code the scripts use: the project folder setting, weighted medians, bootstraps |
| `tests/` | Automatic checks of the shared code, the headline numbers and the public result files |
| `release-data/` | Small public result files (CC BY 4.0) that the five-minute demo uses |
| `docs/` | Images for this page |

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

## Running the full analysis

Raw downloads and large outputs are not in the repository. The scripts read and write one **project folder** that
holds `data/` and `outputs/`. Tell the scripts where it is (or set the `GEOG392_PROJECT` environment variable):

```shell
python -m common.config --set "path/to/your/projects"
python -m common.config
```

To use your own Earth Engine project, set `GEOG392_EE_PROJECT` (the Code Editor scripts
`extract/view_in_code_editor.js` and `legacy-2025/` name the project inside the file).

- [`RUN_ORDER.md`](RUN_ORDER.md) lists every step in order, with its command, inputs, outputs and the check it passed.
  There is no single run-all script.
- [`RAW_INPUTS.md`](RAW_INPUTS.md) gives each raw file's source and SHA-256 checksum.
- The Railroad Commission updates its pipeline lines twice a week, so the saved copy of Oct 6, 2026 (checksum in
  RAW_INPUTS.md) is the recorded starting point.
- The people analysis (`analysis/people/`) rebuilds its parcel and flood inputs from public downloads with
  `prep/people_inputs.py`; owner and mailing fields are never read. Statewide it needs about 11 GB of downloads and
  up to 28 GB of disk, so point `--raw` and `--out` at a folder that is not synced to the cloud. If TxGIO's server
  refuses the script, it prints the file's address: download it in a browser and rerun with `--no-download`.
  `GEOG392_PARCELS`, `GEOG392_PARCEL_VALUES` and `GEOG392_FLOOD` point the people scripts at the three files. FEMA's
  flood service has changed since the Nov 20 run, so the flood class differs at 6 of the 296,191 segments.
- The StoryMap scripts (`publish/storymap/`) update the author's ArcGIS Online items unless `GEOG392_WEBMAP_ID`,
  `GEOG392_WEBSCENE_ID`, `GEOG392_DASHBOARD_ID` and `GEOG392_PORTAL_URL` point to your own. The story text is not
  included.
- Two parts of the spill recurrence study need the larger v3 zones; see its
  [README](analysis/spill_recurrence/README.md). The web map's data files are built by `publish/webmap/build_data.py`;
  see its [README](publish/webmap/README.md).
- Inputs gathered by hand, which no code can rebuild, are kept as recorded files: pipeline in-service dates with a
  source link per row and observations from aerial photos ([`analysis/exploration/inputs/`](analysis/exploration/inputs/README.md)),
  the photo check answers (`discovery/inputs/`) and the frozen test rules (`audit/freeze/`).

## Reproducibility

- **Clean-slate rerun, Nov 28, 2026.** Every step after the Earth Engine exports (run once, in October 2026) was
  rebuilt from this repository in empty folders and compared with the saved results. The zones, the census table
  (296,191 segments), the headline (1.76% [1.61, 1.94]), the spill tests H2 to H5, the Project database, the later
  analyses and the StoryMap figures came out identical. Three known differences are explained in RUN_ORDER.md: the 3D
  lidar scene's point thinning is not repeatable (about 0.01% of points), the Texas hill shading differs slightly, and
  a fix to how stacked parcels are picked moves only the land-value tests, none of which finds a difference before
  or after.
- **GIS Day check, Nov 27, 2026.** Every number and figure in the GIS Day talk (Nov 17, 2026) was traced to a script
  in this repository, rerun and compared with the saved output.
- **Seeds.** The bootstraps (`common/stats.py`) and the spill reshuffles use fixed seeds set by the calling scripts.
  The same seed gives the same interval only if rows arrive in the same order; point estimates do not depend on it.
- **Frozen rules.** The spill test rules were frozen before the results were read; `audit/freeze/` holds them with
  their SHA-256.
- **Release copy.** This repository is a release copy of the development repository. Some comments and run notes
  mention working documents (plans and audit logs) that are not included.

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
