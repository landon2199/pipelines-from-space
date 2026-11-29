# Release data

Small public result files from the project, so the main results can be read, mapped and charted without the
project's raw data or an Earth Engine account. Released under [CC BY 4.0](../LICENSE-DATA.md); the source data keep
their own terms (see the main README's data credits).

First results from a student project: they describe associations, not causes. A greenness gap is not evidence of a
leak, and one hexagon's or county's number is noisier than the statewide or ecoregion figures.

| File | Rows | What it holds |
|---|---|---|
| `headline_table.csv` | 1 | The statewide headline: % less green within 50 m of the pipe than matched land 500-1,000 m away, per km of corridor ground, springs 2018-2026, with its 95% interval (whole pipeline systems resampled) |
| `ecoregions_table.csv` | 12 | The same per EPA Level III ecoregion, with segments and corridor km (Arizona/New Mexico Mountains has no measured pipe: blank) |
| `by_spring_table.csv` | 19 | The statewide NDVI gap in each spring 2008-2026 (Landsat 2008-2017 put on the Sentinel-2 scale). Negative = less green beside the pipe. Divided by the fixed baseline 0.365 (the nearby land's mean NDVI, 2018-2026) it gives the percent per spring |
| `hexagons_10km.geojson` | 6,039 | 10 km hexagons with 5 or more measured segments: segments, km of pipe and of corridor ground, `pct_less` (positive = less green), `class` |
| `counties.geojson` | 254 | Texas counties, same fields (counties with under 20 km of corridor ground have no value) |
| `ecoregions.geojson` | 12 | Ecoregion outlines with the headline per ecoregion and its interval |
| `spills.geojson` | 172 | PHMSA-reported spill events since 2010 (reports within 50 m and 30 days merged), with where each stands in the spill tests and the team photo check's answer |

All layers are WGS 84 (longitude, latitude), coordinates rounded to 5 decimals; county and ecoregion outlines are
simplified 100 m with shared boundaries kept.

**How they were made.** `python publish/webmap/build_data.py --skip-tiles --out release-data` writes these files from
the Project database (`publish/project_database.py`), which is built from the census results (see `RUN_ORDER.md`,
stages 4 and 5). On Nov 27, 2026 a rebuild matched these files in rows, fields, values and coordinates; only the
GeoJSON spacing depends on the GDAL version.

**Quick look.** `python publish/charts/readme_figures.py` draws the front-page map and charts from these files.

SHA-256 (Nov 27, 2026):

```
7f23a854d9f79afce6ece2b38cc5069b08b5d4656e4a9418dc87748a50c8f9b4  by_spring_table.csv
c4b2958d279379a5a46765a99ff0d77b5e69baa3ba7464f2ef25af8c84a26d21  counties.geojson
ce8fe5e8788df776afa0ccdbe1b5b1490f1e03c48f99d2045ece8583944c1386  ecoregions.geojson
241d5ddd0a72e34d558ea29bc062c34bbafbb3208b13fce017d988cad705f7ec  ecoregions_table.csv
60927378cab03dc1b4e1360852f399b37679ab0c91de837f352d74747448f055  headline_table.csv
a5c417dcbd55687100f1613c2726942649e15d1f62f0d2e6578870c39a4535ea  hexagons_10km.geojson
79cbae116be2f04e04ef3d45aa66afccebeba57c644cefffb1f4189f4affcc17  spills.geojson
```
