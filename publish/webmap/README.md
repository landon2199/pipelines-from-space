# Web map page

`index.html` is a MapLibre page that reads vector tiles and tables from the folder it is served from. **The data files
are not in this repository; `build_data.py` rebuilds them from the Project database.**

| File | Holds |
|---|---|
| `pipeline_segments.pmtiles` | The measured 1 km segments as vector tiles (zoom 8 to 12) |
| `hexagons_10km.geojson`, `counties.geojson`, `ecoregions.geojson` | The gap summarized by area |
| `spills.geojson` | The reported spill events since 2010 |
| `ecoregions_table.csv`, `by_spring_table.csv`, `headline_table.csv` | Tables behind the charts |

To build them, run from the repository root (the project folder must be set; see `common/config.py`):

```
python publish/webmap/build_data.py --out "path/to/that folder"
```

Without `--out` the files go to `outputs/publish/webmap` in the project folder. The script reads the Project database
read-only and copies its numbers (nothing is recomputed). The slow step is the tile file (a few minutes, a few GB of
memory); `--skip-tiles` leaves it out. It needs no program beyond `requirements.txt`: the tiles are written by GDAL's
PMTiles driver inside `pyogrio`. The tile contents are the same from run to run, but the file is not byte-for-byte
identical across GDAL versions, and the GeoJSON spacing differs a little between GDAL versions (the content does not).

With the files in one folder, copy `index.html` there and run (the tile file needs a server that answers HTTP range
requests, which `serve.py` does):

```
python publish/webmap/serve.py "path/to/that folder"
```

Then open http://127.0.0.1:8393. The page loads its map libraries and background map from the internet.
