"""The project's ArcGIS StoryMap, "Pipelines from Space" (fall 2026 class project), with its web maps and 3D web scene, built
from files already made (Oct 21-22). Uses Esri
gis knowledge and courses"). Esri practice throughout (Spatial Data Science MOOC section 6, ArcGIS Online cartography):
  - one hosted feature service, Web Mercator, every item with a summary, description, credits and terms of use;
  - diverging colors centered on 0 for signed values; scale-dependent pipelines; Arcade pop-ups that say each number
    in words; a time slider over the 19 springs (time-enabled layer); the space-time cube in 3D (a web scene whose
    hexagons float at a height set by their spring, Arcade feature expression); Living Atlas imagery (Esri World
    Imagery; Sentinel-2 Views with NDVI) for looking at a place;
  - the story: a sidecar map tour across Texas, interactive maps, a swipe, a code block, alt text on every picture.
Numbers are read from the results (plan D50: the headline per km of corridor ground), except the spill sentences
(SPILLS below, from the spill summaries).

Runs only with ArcGIS Pro's Python, signed in through ArcGIS Pro (GIS("pro")), so no password or key is handled here:
  "C:/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe" publish/story_map.py [--keep-layers]
(--keep-layers: reuse the hosted layers already published; rebuild the maps, scene and story.)
Everything stays private (owner only) until the owner shares it. Item IDs are kept in outputs/publish/storymap/items.json,
so a rerun updates the same items and the story keeps its link. The story is saved as a draft; the owner presses Publish
in the StoryMaps builder (the API's publish step needs a token, which an ArcGIS Pro sign-in does not expose).
"""

import json
import math
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# the stop comes before the ArcGIS imports, so it works in any Python and before any sign-in
if __name__ == "__main__":
    from common.config import retired

    retired(
        "publish/story_map.py",
        "The StoryMap was dropped on Nov 14 and its layer geodatabases were taken out of the shared folder; this program publishes to ArcGIS Online.",
        "outputs/publish/webmap, built from the Project database",
    )

import arcpy  # noqa: E402
import pandas as pd
from arcgis.apps.storymap import (
    Code,
    Gallery,
    Image,
    Language,
    Map,
    Scales,
    Separator,
    Sidecar,
    StoryMap,
    Swipe,
    Table,
    Text,
    TextStyles,
)
from arcgis.apps.storymap.story_content import SidecarSlide
from arcgis.features import FeatureLayer
from arcgis.gis import GIS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P, R  # noqa: E402

OUT = P / "outputs" / "publish" / "storymap"
ITEMS = OUT / "items.json"
FOLDER = "GEOG 392 Group 10"
TAGS = ["GEOG 392", "Group 10", "Texas", "pipelines", "Sentinel-2", "Landsat", "NDVI", "spills", "space-time"]
PACK = P / "outputs" / "maps" / "Talk and web map pack"
FIG = PACK / "figures"
ASSETS = P / "presentations" / "assets"
SPACE = R / "space_time_census"
D50 = R / "every_pipeline_record" / "headline_D50"
CREDITS = (
    "GEOG 392 Group 10, Texas A&M University. Data: Railroad Commission of Texas pipelines; U.S. PHMSA spill "
    "reports; ESA Copernicus Sentinel-2; USGS Landsat and NLCD; USDA NAIP; U.S. EPA Level III ecoregions; "
    "imagery processed in Google Earth Engine; analysis in Python and ArcGIS Pro."
)
TERMS = (
    "First results of a student project, not findings: numbers change as they are checked. Not for regulatory or "
    "safety use. Pipeline locations are the Railroad Commission's public map, which is approximate."
)
# the spill sentences, as in the spill summaries (h2_SUMMARY.md, h3_v2_SUMMARY.md, the photo check)
SPILLS = {
    "headline": "On natural land, spill sites were about <strong>20% less green</strong> than matched spots on their "
    "own pipeline the first spring after (Landsat, 34 spills, 95% interval 11 to 29%; Sentinel-2 19% on "
    "18 spills). A randomization test (Edgington and Onghena 2007), adapted for this design so that each "
    "spill site is treated as just one of its own spots, finds this unlikely to be chance (p < 0.001, on 34 spills).",
    "typical": "The typical (median) spill lost about 11% (Landsat; Sentinel-2 10%): a few large losses pull the "
    "average up to 20%.",
    "rings": "The greenness gap fades with distance from the spill (rings at 0 to 25, 25 to 50, 50 to 100 and 100 to "
    "200 m): on average about 24%, 13 to 17%, about 6% and about none (H3). Landsat (29 spills) is firm; "
    "the Sentinel-2 result (15 spills) rests on one spill. The H3 rule was revised after an automated "
    "review pass by AI agents on the first run; the first rule gives the same verdict.",
    "h2": "Our hypothesis H2 asks whether a spill of 50 barrels or more stays less green into the second spring "
    "after. By the rule we set in advance, Sentinel-2 decides, and H2 is <strong>not supported</strong>: 29% "
    "less green the first spring (11 spills, 10 to 48%; typical spill 23%) but only 12% the second spring "
    "(8 spills, one-sided p 0.09; randomization p 0.07). Landsat, our replication set, did show a loss in "
    "both springs (24% on 19 spills, then 16% on 16; both p 0.001 or less), but many are the same spills, so it is "
    "not a separate confirmation; the official verdict stays not supported.",
    "photo": "Our team checked 31 spills in before-and-after aerial photos: 17 showed new ground disturbance at the spill site, and 5 more "
    "showed construction or a new pipeline, which we do not count as spill-related. Of the 30 the satellite "
    "flag had scored, spills it flagged showed new disturbance more often than unflagged ones (14 of 17 against 7 of 13 counting "
    "construction, p 0.10; 11 of 17 against 5 of 13 without it, p 0.15): a hint, not proof.",
    "every": "For the 153 spill events with other spots on their line (Landsat, any land cover), 80% were less green "
    "than their spots the spring after; spots used as fake spills give 50%, and the date moved two years "
    "earlier 48% (Sentinel-2, 73 events: 81%, 53% and 52%).",
    "photos": "We have pulled aerial photos and satellite readings for the 175 reports (before and after photos for "
    "136, one of the two for 39; Landsat readings before and after for 171, Sentinel-2 for 80), including "
    "desert and farm sites, to look at each one.",
    "sites": "171",
    "events": "172",
    "reports": "175",
}
WGS = {"wkid": 102100, "latestWkid": 3857}
PCT_CLASSES = [
    (-1000, -8, "#2166ac", "8% or more greener beside the pipe"),
    (-8, -4, "#67a9cf", "4 to 8% greener"),
    (-4, -1, "#d1e5f0", "1 to 4% greener"),
    (-1, 1, "#f7f7f7", "about the same (within 1%)"),
    (1, 4, "#fddbc7", "1 to 4% less green"),
    (4, 8, "#ef8a62", "4 to 8% less green"),
    (8, 1000, "#b2182b", "8% or more less green"),
]
SPILL_GROUPS = [
    ("Tested", "#7a1f1f", "#7a1f1f"),
    ("Natural land, not testable", "#ffffff", "#7a1f1f"),
    ("Left out: on crops", "#8a8580", "#8a8580"),
    ("Left out: no matching", "#c9c4bd", "#8a8580"),
]
PATTERN_COLORS = [
    ("hot in most springs (persistent, intensifying, consecutive)", "#a50f15"),
    ("hot, new in 2026", "#ef6548"),
    ("hot in some springs (sporadic, oscillating, diminishing, historical)", "#fcbba1"),
    ("cold in most springs, or new", "#2171b5"),
    ("cold in some springs", "#c6dbef"),
    ("no pattern", "#e3e3e3"),
]
CO_COLORS = [
    ("cluster of big gaps (much less green beside the pipe)", "#a50f15"),
    ("cluster of small or no gaps (or greener beside the pipe)", "#2171b5"),
    ("outlier: a much bigger gap than its neighbors", "#f16913"),
    ("outlier: a much smaller gap than its neighbors", "#6baed6"),
]
# the map tour: (title, text, web map, lon/lat box)
TOUR_BOXES = {
    "texas": (-106.7, 25.8, -93.5, 36.6),
    "south": (-99.9, 27.2, -97.8, 29.0),
    "edwards": (-101.9, 29.9, -99.7, 31.4),
    "pines": (-95.3, 30.9, -93.7, 32.1),
    "farms": (-97.7, 30.7, -96.1, 32.1),
}


def rgba(hex_color: str, alpha: int = 255) -> list:
    return [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)] + [alpha]


def fill(color: str, alpha: int = 235) -> dict:
    return {
        "type": "esriSFS",
        "style": "esriSFSSolid",
        "color": rgba(color, alpha),
        "outline": {"type": "esriSLS", "style": "esriSLSSolid", "color": [0, 0, 0, 0], "width": 0},
    }


def extent(box) -> dict:
    """A lon/lat box as a Web Mercator extent."""

    def m(lon, lat):
        return lon * 20037508.34 / 180, math.log(math.tan((90 + lat) * math.pi / 360)) * 20037508.34 / math.pi

    (x0, y0), (x1, y1) = m(box[0], box[1]), m(box[2], box[3])
    return {"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1, "spatialReference": WGS}


def load_items() -> dict:
    return json.loads(ITEMS.read_text()) if ITEMS.exists() else {}


def save_items(items: dict):
    ITEMS.write_text(json.dumps(items, indent=1))


def numbers() -> dict:
    """The headline and its parts (plan D50), the space-time counts, read from the results."""
    t = pd.read_csv(D50 / "headline.csv")
    h = t[t["clusters"] == t["headline_interval_from"]].set_index(["estimand", "group"])
    g, p = h.loc["per km of corridor ground"], h.loc["per km of mapped pipe"]
    e = pd.read_csv(SPACE / "emerging_main.csv")
    eco = dict(arcpy.da.SearchCursor(f"{SPACE / 'space_time_census.gpkg'}/main.hexagons", ["hex_id", "ecoregion"]))
    strong = e["pattern"].isin(["Persistent Hot Spot", "Intensifying Hot Spot", "Consecutive Hot Spot"])
    hot_by = e[strong]["hex_id"].map(eco).value_counts()
    cps = pd.read_csv(SPACE / "per_spring.csv", index_col=0)["change_points"]
    al = pd.read_csv(SPACE / "along_line.csv", usecols=["piece_m", "gi_bin", "ecoregion", "neighbors"])
    hot_al = al[al["gi_bin"] >= 2].groupby("ecoregion")["piece_m"].sum().sort_values(ascending=False) / 1000
    tested = al[al["neighbors"] >= 2].groupby("ecoregion").size()
    regions = g.drop(index=["Texas", "Texas, lone pipes", "Texas, shared corridors"]).sort_values(
        "pct_less", ascending=False
    )
    return {
        "pct": f"{g.loc['Texas', 'pct_less']:.1f}%",
        "lo": f"{g.loc['Texas', 'pct_lo95']:.1f}",
        "hi": f"{g.loc['Texas', 'pct_hi95']:.1f}",
        "pipe": f"{p.loc['Texas', 'pct_less']:.1f}%",
        "lone": f"{g.loc['Texas, lone pipes', 'pct_less']:.1f}%",
        "shared": f"{g.loc['Texas, shared corridors', 'pct_less']:.1f}%",
        "segments": f"{int(g.loc['Texas', 'segments']):,}",
        "regions": regions,
        "strong_hot": int(strong.sum()),
        "hot_by": hot_by,
        "cp2018": int(cps[2018]),
        "cpmax": int(cps.max()),
        "cpmax_year": int(cps.idxmax()),
        "cpmed": int(cps.drop(index=[2008, 2018], errors="ignore").median()),
        "hot_km": f"{al.loc[al['gi_bin'] >= 2, 'piece_m'].sum() / 1000:,.0f}",
        "hot_al_region": hot_al.index[0],
        "hot_al_km": f"{hot_al.iloc[0]:,.0f}",
        "hot_al_share": f"{(al[(al['gi_bin'] >= 2) & (al['ecoregion'] == hot_al.index[0])].shape[0] / tested[hot_al.index[0]]):.0%}",
    }


# (1) layers ------------------------------------------------------------------------------------------------------------
LAYERS = [
    ("web", "spills", "spills"),
    ("web", "ecoregions", "ecoregions"),
    ("web", "pipelines_measured", "pipelines"),
    ("space", "hexagons", "hexagons"),
    ("input", "hex_springs", "hex_springs"),
    ("space", "cube_bins", "cube_bins"),
    ("space", "stretches_along_line", "stretches"),
]
TIME_LAYERS = ("hex_springs", "cube_bins")


def layers(gis: GIS, items: dict) -> dict:
    """Every layer in one file geodatabase (Web Mercator), zipped and published as one hosted feature service; the
    springs layers are time-enabled for the time slider."""
    gdb = OUT / "Group 10 StoryMap layers v2.gdb"
    if arcpy.Exists(str(gdb)):
        arcpy.management.Delete(str(gdb))
    arcpy.management.CreateFileGDB(str(OUT), gdb.name)
    arcpy.env.overwriteOutput = True
    arcpy.env.outputCoordinateSystem = arcpy.SpatialReference(3857)
    src = {
        "web": PACK / "web map layers" / "Group 10 web map layers.gpkg",
        "space": SPACE / "space_time_census.gpkg",
        "input": SPACE / "input.gpkg",
    }
    for where, layer, name in LAYERS:
        arcpy.conversion.ExportFeatures(f"{src[where]}/main.{layer}", str(gdb / name))
    fields = {f.name for f in arcpy.ListFields(str(gdb / "hexagons"))}
    for old in ("group", "group_"):  # a reserved word in SQL; the export may already add "_"
        if old in fields:
            arcpy.management.AlterField(str(gdb / "hexagons"), old, "pattern_group", "pattern_group")
    arcpy.env.outputCoordinateSystem = None
    arcpy.management.ClearWorkspaceCache(str(gdb))
    zipped = str(OUT / "Group 10 StoryMap layers v2.zip")
    with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED) as z:
        for f in gdb.iterdir():
            if not f.name.endswith(".lock"):  # ArcGIS's own lock files stay behind
                z.write(f, f"{gdb.name}/{f.name}")
    props = {
        "type": "File Geodatabase",
        "title": "Group 10 Pipelines from Space layers v2 (source)",
        "tags": TAGS,
        "snippet": "Source file geodatabase for the Group 10 StoryMap, web maps and 3D scene (GEOG 392, Texas A&M).",
    }
    if "source2" in items:
        src_item = gis.content.get(items["source2"])
        src_item.update(item_properties=props, data=zipped)
        fl = src_item.publish(overwrite=True)
    else:
        src_item = gis.content.add(props, data=zipped, folder=FOLDER)
        fl = src_item.publish()
        items["source2"] = src_item.id
    describe(
        fl,
        "Group 10 Pipelines from Space layers",
        "Spills, ecoregions, measured pipelines, 10 km hexagons, hexagons by spring (time), the space-time cube and "
        "hot stretches along the pipe (first results).",
        "<p>Layers behind the Group 10 StoryMap <em>Pipelines from Space</em> (GEOG 392, Texas A&amp;M, fall 2026). "
        "% less green = how much less green the land within 50 m of a pipeline is than matched land 500-1,000 m "
        "away with no pipeline, as a share of that land's greenness (NDVI, spring). Positive = less green beside "
        "the pipe. Hexagons: 10 km, 5 or more measured 1 km segments; each segment weighs its corridor ground "
        "(plan D50).</p>",
    )
    items["layers2"] = fl.id
    save_items(items)
    urls = {lyr.properties.name: lyr.url for lyr in fl.layers}
    for name in TIME_LAYERS:  # time-enable the springs for the time slider
        FeatureLayer(urls[name], gis).manager.update_definition(
            {
                "timeInfo": {
                    "startTimeField": "spring",
                    "endTimeField": None,
                    "trackIdField": None,
                    "timeInterval": 1,
                    "timeIntervalUnits": "esriTimeUnitsYears",
                    "timeReference": None,
                    "hasLiveData": False,
                }
            }
        )
    return urls


def describe(item, title: str, snippet: str, description: str, thumbnail: Path | None = None):
    item.update(
        item_properties={
            "title": title,
            "tags": TAGS,
            "snippet": snippet,
            "description": description,
            "accessInformation": CREDITS,
            "licenseInfo": TERMS,
        },
        thumbnail=str(thumbnail) if thumbnail and thumbnail.exists() else None,
    )


# (2) web maps and the 3D scene -----------------------------------------------------------------------------------------
def arcade(name: str, expression: str) -> dict:
    return {"name": name, "title": name, "expression": expression, "returnType": "string"}


PCT_WORDS = arcade(
    "words",
    "var p = $feature.pct_less; if (IsEmpty(p)) { return 'no measured pipe'; } "
    "if (Abs(p) < 1) { return 'about as green as'; } "
    "return Text(Abs(p), '#,##0.0') + '% ' + IIf(p > 0, 'less green than', 'greener than');",
)


def hex_popup() -> dict:
    return {
        "title": "{ecoregion}: {expression/words} nearby land",
        "description": "<p>Within 50 m of the pipelines in this 10 km hexagon ({segments} measured km), the land is "
        "<b>{expression/words}</b> matched land 500-1,000 m away (Sentinel-2, springs 2018-2026).</p>"
        "<p>Pattern 2008-2026: {pattern}. Change points: {num_chpt}. Local Moran's I: {co_label}.</p>",
        "expressionInfos": [PCT_WORDS],
        "showAttachments": False,
    }


def layer(
    url: str,
    title: str,
    renderer: dict | None = None,
    pop: dict | None = None,
    visible: bool = True,
    min_scale: int = 0,
    opacity: float = 1.0,
    kind: str = "ArcGISFeatureLayer",
    **extra,
) -> dict:
    lyr = {
        "id": title.lower().replace(" ", "_")[:40],
        "title": title,
        "url": url,
        "layerType": kind,
        "visibility": visible,
        "opacity": opacity,
        **extra,
    }
    if kind == "ArcGISFeatureLayer":
        lyr["layerDefinition"] = {"drawingInfo": {"renderer": renderer}, "minScale": min_scale, "maxScale": 0}
    if pop:
        lyr["popupInfo"] = pop
    return lyr


def unique(field: str, classes: list[tuple[str, dict, str]]) -> dict:
    return {
        "type": "uniqueValue",
        "field1": field,
        "uniqueValueInfos": [{"value": v, "label": lbl, "symbol": sym} for v, sym, lbl in classes],
    }


def pct_renderer(field: str = "pct_less") -> dict:
    return {
        "type": "classBreaks",
        "field": field,
        "minValue": PCT_CLASSES[0][0],
        "classBreakInfos": [{"classMaxValue": hi, "label": lbl, "symbol": fill(c)} for lo, hi, c, lbl in PCT_CLASSES],
    }


def living_atlas(gis: GIS) -> dict:
    """Esri World Imagery and, if this account can reach it, Living Atlas Sentinel-2 Views drawn as NDVI."""
    out = {
        "imagery": layer(
            "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer",
            "Aerial imagery (Esri World Imagery; zoom in)",
            visible=False,
            kind="ArcGISTiledMapServiceLayer",
        )
    }
    hits = gis.content.search(
        'title:"Sentinel-2 Views" owner:esri', item_type="Imagery Layer", outside_org=True, max_items=5
    )
    s2 = next((i for i in hits if i.title.strip() == "Sentinel-2 Views"), None)
    if s2 is not None:
        out["sentinel2"] = layer(
            s2.url,
            "Sentinel-2 Views, NDVI (Esri Living Atlas; zoom in)",
            visible=False,
            kind="ArcGISImageServiceLayer",
            itemId=s2.id,
            renderingRule={"rasterFunction": "NDVI Colorized"},
            minScale=600_000,
        )
    return out


def webmap_json(ops: list, time: bool = False) -> dict:
    data = {
        "operationalLayers": ops,
        "version": "2.31",
        "authoringApp": "ArcGIS API for Python",
        "authoringAppVersion": "2.4",
        "spatialReference": WGS,
        "initialState": {"viewpoint": {"targetGeometry": extent(TOUR_BOXES["texas"])}},
        "baseMap": {
            "title": "Light Gray Canvas",
            "baseMapLayers": [
                {
                    "id": "gray_base",
                    "title": "World Light Gray Base",
                    "layerType": "ArcGISTiledMapServiceLayer",
                    "url": "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer",
                    "visibility": True,
                    "opacity": 1,
                },
                {
                    "id": "gray_ref",
                    "title": "World Light Gray Reference",
                    "layerType": "ArcGISTiledMapServiceLayer",
                    "url": "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer",
                    "visibility": True,
                    "opacity": 1,
                    "isReference": True,
                },
            ],
        },
    }
    if time:
        data["widgets"] = {
            "timeSlider": {
                "properties": {
                    "startTime": 1206921600000,
                    "endTime": 1775001600000,
                    "thumbCount": 1,
                    "thumbMovingRate": 1500,
                    "timeStopInterval": {"interval": 1, "units": "esriTimeUnitsYears"},
                }
            }
        }
    return data


def scene_json(urls: dict) -> dict:
    """The space-time cube in 3D (MOOC section 4, "Visualize Space Time Cube in 3D", in a web scene): every hexagon
    that is a hot or cold spot (95%+) in a spring, as a slab floating at a height set by the spring (Arcade), 2008 at
    the bottom, 2026 at the top; the ecoregions draped on the ground."""

    def slab(color):
        return {
            "type": "PolygonSymbol3D",
            "symbolLayers": [
                {"type": "Extrude", "size": 11000, "material": {"color": rgba(color)[:3], "transparency": 10}}
            ],
        }

    cube = {
        "id": "cube",
        "title": "Hot (red) and cold (blue) spots each spring, 2008 at the bottom to 2026 at the top",
        "url": urls["cube_bins"],
        "layerType": "ArcGISFeatureLayer",
        "visibility": True,
        "opacity": 1,
        "elevationInfo": {
            "mode": "absoluteHeight",
            "unit": "meters",
            "featureExpressionInfo": {"expression": "($feature.year - 2007) * 15000"},
        },
        "layerDefinition": {
            "drawingInfo": {
                "renderer": {
                    "type": "uniqueValue",
                    "field1": "spot",
                    "uniqueValueInfos": [
                        {"value": "hot", "label": "hot spot that spring", "symbol": slab("#b2182b")},
                        {"value": "cold", "label": "cold spot that spring", "symbol": slab("#2166ac")},
                    ],
                }
            }
        },
        "popupInfo": {
            "title": "Spring {year}: {spot} spot",
            "description": "<p>This hexagon was a {spot} spot in spring {year}: its pipelines were "
            "{pct_less}% less green than nearby land (negative = greener), compared with "
            "the rest of Texas that spring.</p>",
        },
    }
    eco = {
        "id": "eco",
        "title": "Ecoregions",
        "url": urls["ecoregions"],
        "layerType": "ArcGISFeatureLayer",
        "visibility": True,
        "opacity": 1,
        "layerDefinition": {
            "drawingInfo": {
                "renderer": {
                    "type": "simple",
                    "symbol": {
                        "type": "PolygonSymbol3D",
                        "symbolLayers": [
                            {
                                "type": "Fill",
                                "material": {"color": [255, 255, 255], "transparency": 100},
                                "outline": {"color": [90, 90, 90], "size": 1},
                            }
                        ],
                    },
                }
            }
        },
    }
    camera = {
        "position": {"x": -11000000, "y": 2350000, "z": 700000, "spatialReference": WGS},
        "heading": 352,
        "tilt": 64,
    }
    return {
        "operationalLayers": [eco, cube],
        "version": "1.33",
        "authoringApp": "ArcGIS API for Python",
        "authoringAppVersion": "2.4",
        "viewingMode": "global",
        "spatialReference": WGS,
        "initialState": {
            "viewpoint": {"camera": camera},
            "environment": {
                "lighting": {
                    "type": "sun",
                    "datetime": 1776790800000,
                    "displayUTCOffset": -5,
                    "directShadowsEnabled": False,
                },
                "atmosphereEnabled": True,
                "starsEnabled": False,
            },
        },
        "baseMap": {
            "title": "Light Gray Canvas",
            "baseMapLayers": [
                {
                    "id": "gray_base",
                    "title": "World Light Gray Base",
                    "layerType": "ArcGISTiledMapServiceLayer",
                    "url": "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer",
                    "visibility": True,
                    "opacity": 1,
                }
            ],
        },
        "ground": {
            "layers": [
                {
                    "id": "terrain",
                    "title": "Terrain3D",
                    "layerType": "ArcGISTiledElevationServiceLayer",
                    "url": "https://elevation3d.arcgis.com/arcgis/rest/services/WorldElevation3D/Terrain3D/ImageServer",
                    "visibility": True,
                }
            ]
        },
    }


def webmaps(gis: GIS, items: dict, urls: dict) -> dict:
    ecoregions = layer(
        urls["ecoregions"],
        "Ecoregions (EPA Level III)",
        {
            "type": "simple",
            "symbol": {
                "type": "esriSFS",
                "style": "esriSFSNull",
                "outline": {"type": "esriSLS", "style": "esriSLSSolid", "color": [110, 110, 110, 255], "width": 0.8},
            },
        },
        {
            "title": "{ecoregion}",
            "description": "<p>{ecoregion}: the land within 50 m of a pipeline is "
            "{pct_less}% less green than nearby land (95% interval {pct_lo95} to {pct_hi95}%).</p>",
        },
    )
    pipes = layer(
        urls["pipelines"],
        "Pipelines measured (zoom in)",
        {
            "type": "simple",
            "symbol": {"type": "esriSLS", "style": "esriSLSSolid", "color": [150, 140, 135, 255], "width": 0.6},
        },
        min_scale=1_500_000,
    )
    stretch = layer(
        urls["stretches"],
        "Hot and cold stretches along the pipe (Gi*, zoom in)",
        unique(
            "stretch",
            [
                (
                    "hot",
                    {"type": "esriSLS", "style": "esriSLSSolid", "color": rgba("#b2182b"), "width": 2.5},
                    "hot stretch: much less green along this line",
                ),
                (
                    "cold",
                    {"type": "esriSLS", "style": "esriSLSSolid", "color": rgba("#2166ac"), "width": 2.5},
                    "cold stretch: little or no gap along this line",
                ),
            ],
        ),
        {
            "title": "{operator}: a {stretch} stretch",
            "description": "<p>{system_name}. This 1 km segment and "
            "the segments around it on the same line are {expression/words} nearby land, more than usual "
            "(Gi* z = {gi_z}).</p>",
            "expressionInfos": [PCT_WORDS],
        },
        min_scale=3_000_000,
    )
    hexes = layer(urls["hexagons"], "% less green beside pipelines, 10 km hexagons", pct_renderer(), hex_popup())
    la = living_atlas(gis)
    values = sorted(
        {r[0] for r in arcpy.da.SearchCursor(str(OUT / "Group 10 StoryMap layers v2.gdb" / "spills"), ["test_group"])}
    )
    spill_classes = [
        (
            v,
            {
                "type": "esriSMS",
                "style": "esriSMSCircle",
                "color": rgba(c),
                "size": 7,
                "outline": {"color": rgba(o), "width": 1},
            },
            v,
        )
        for v in values
        for g, c, o in SPILL_GROUPS
        if v.startswith(g)
    ]
    spills = layer(
        urls["spills"],
        "Reported spills since 2010 (PHMSA)",
        unique("test_group", spill_classes),
        {
            "title": "Spill {spill_id}, {date}",
            "description": "<p>{barrels} barrels of {product}; cause: {cause}. "
            "In our tests: {test_group}. Team photo check, new ground disturbance: {photo_dmg}.</p>",
        },
    )
    hex_fields = {f["name"] for f in FeatureLayer(urls["hexagons"], gis).properties.fields}
    pattern_field = "pattern_group" if "pattern_group" in hex_fields else "group_"
    patterns = layer(
        urls["hexagons"],
        "Emerging hot spots, 2008-2026 (exploratory)",
        unique(pattern_field, [(v, fill(c), v) for v, c in PATTERN_COLORS]),
        hex_popup(),
    )
    clusters = layer(
        urls["hexagons"],
        "Clusters and outliers, 2018-2026 (Local Moran's I)",
        unique("co_label", [(v, fill(c), v) for v, c in CO_COLORS]),
        hex_popup(),
        visible=False,
    )
    springs = layer(
        urls["hex_springs"],
        "% less green beside pipelines, each spring",
        pct_renderer(),
        {
            "title": "Spring {year}: {expression/words} nearby land",
            "expressionInfos": [PCT_WORDS],
            "description": "<p>The land within 50 m of the pipelines in this hexagon, spring {year} "
            "({segments_spring} segments). Landsat before 2018, put on the Sentinel-2 scale.</p>",
        },
    )
    maps = {
        "map_land": (
            "Group 10: how much less green the land beside pipelines is",
            "% less green within 50 m of a pipeline than matched land nearby, 10 km hexagons (2018-2026), "
            "with hot stretches along the pipe and imagery to zoom in on.",
            [hexes, ecoregions, pipes, stretch, la["imagery"]] + ([la["sentinel2"]] if "sentinel2" in la else []),
            False,
            SPACE / "figure_clusters_outliers.png",
        ),
        "map_time": (
            "Group 10: every spring, 2008-2026",
            "The beside-pipe gap in each 10 km hexagon, spring by spring (time slider). Landsat 2008-2017 "
            "on the Sentinel-2 scale, Sentinel-2 2018-2026.",
            [springs, ecoregions],
            True,
            SPACE / "figure_change_points.png",
        ),
        "map_patterns": (
            "Group 10: hot spots over time (exploratory)",
            "Emerging hot spots of % less green beside pipelines, springs 2008-2026, and clusters and "
            "outliers (Local Moran's I). From the Esri Spatial Data Science MOOC.",
            [patterns, clusters, ecoregions],
            False,
            SPACE / "figure_emerging_hot_spots.png",
        ),
        "map_spills": (
            "Group 10: reported spills and our tests",
            "Every reported pipeline spill since 2010 (federal PHMSA reports) by where it stands in our "
            "tests, with imagery to zoom in on.",
            [pipes, spills, la["imagery"]] + ([la["sentinel2"]] if "sentinel2" in la else []),
            False,
            FIG / "spill_map.png",
        ),
    }
    out = {}
    for key, (title, snippet, ops, time, thumb) in maps.items():
        props = {
            "type": "Web Map",
            "title": title,
            "snippet": snippet,
            "tags": TAGS,
            "text": json.dumps(webmap_json(ops, time)),
            "extent": [[-106.65, 25.84], [-93.5, 36.5]],
            "typeKeywords": "ArcGIS Online, Explorer Web Map, Map, Online Map, Web Map",
        }
        if key in items:
            item = gis.content.get(items[key])
            item.update(item_properties=props)
        else:
            item = gis.content.add(props, folder=FOLDER)
            items[key] = item.id
        describe(item, title, snippet, f"<p>{snippet}</p><p>{TERMS}</p>", thumb)
        out[key] = item
    props = {
        "type": "Web Scene",
        "title": "Group 10: the space-time cube in 3D",
        "snippet": "Hot and cold spots of the beside-pipe gap in every spring 2008-2026, stacked by spring.",
        "tags": TAGS,
        "text": json.dumps(scene_json(urls)),
        "extent": [[-106.65, 25.84], [-93.5, 36.5]],
        "typeKeywords": "3D, Web Scene, ViewingMode-Global, Map, Scene",
    }
    if "scene_cube" in items:
        scene = gis.content.get(items["scene_cube"])
        scene.update(item_properties=props)
    else:
        scene = gis.content.add(props, folder=FOLDER)
        items["scene_cube"] = scene.id
    describe(
        scene,
        props["title"],
        props["snippet"],
        "<p>Each slab is a 10 km hexagon that was a hot spot (red) or cold spot (blue) at 95% or more in one "
        "spring, from Emerging Hot Spot Analysis in ArcGIS Pro; height = spring (2008 at the bottom).</p>",
        SPACE / "figure_emerging_hot_spots.png",
    )
    out["scene_cube"] = scene
    save_items(items)
    return out


# (3) the story ---------------------------------------------------------------------------------------------------------
def text(s, body: str, style=TextStyles.PARAGRAPH):
    s.add(Text(body, style))


def picture(s, path: Path, caption: str, alt: str):
    s.add(Image(str(path)), caption=caption, alt_text=alt)


def table(rows: list[list[str]]) -> Table:
    """A table block from rows (the first is the header): cells keyed by row and column numbers as text."""
    return Table(
        df=pd.DataFrame(
            {str(c): {str(r): {"value": row[c]} for r, row in enumerate(rows)} for c in range(len(rows[0]))}
        )
    )


def bullets(s, lines: list[str]):
    s.add(Text("".join(f"<li>{x}</li>" for x in lines), TextStyles.BULLETLIST))


def tour(s, maps: dict, n: dict):
    """A docked sidecar: the narrative scrolls on the left while the map flies to each place."""
    r = n["regions"]
    stops = [
        (
            "texas",
            "map_land",
            "Across Texas",
            f"Red hexagons: the land within 50 m of the pipelines is less green than matched land nearby; blue: "
            f"greener. Statewide, {n['pct']} less green per km of corridor ground.",
        ),
        (
            "south",
            "map_land",
            "South Texas brush country",
            f"The Southern Texas Plains have the largest share, {r.loc['Southern Texas Plains', 'pct_less']:.1f}%, and "
            "also the largest gap in greenness itself.",
        ),
        (
            "edwards",
            "map_land",
            "Hot stretches on the Edwards Plateau",
            "Zoom in: red lines are stretches of one pipeline that are much less green than usual along the line "
            "(an adaptation of Gi*: each segment with the two before and after it). They are places to look at in "
            "aerial photos; the satellite cannot say whether the cause is clearing, upkeep or something else.",
        ),
        (
            "pines",
            "map_patterns",
            "East Texas pine country",
            "In the pine forest, where cleared strips cut through the trees, some hexagons are hot spots in most "
            "springs since 2008.",
        ),
        (
            "farms",
            "map_patterns",
            "Farm country",
            "Cold patterns: in the Blackland Prairies fields reach the pipe on both sides, so there is little gap to see.",
        ),
    ]
    sc = Sidecar(style="docked-panel")
    sc._slides = [
        SidecarSlide(content=[Text(t, TextStyles.HEADING), Text(body)], media=Map(maps[m])) for _, m, t, body in stops
    ]
    s.add(sc)
    for slide, (box, *_rest) in zip(sc.slides, stops):  # Texas at zoom 6, each stop at zoom 8 (1:1.5 million,
        media = slide.media  # close enough to draw the pipelines and hot stretches)
        if isinstance(media, Map):
            media.set_viewpoint(
                extent=extent(TOUR_BOXES[box]), scale=Scales.STATES if box == "texas" else Scales.COUNTIES
            )
            media.show_legend = True


def story(gis: GIS, items: dict, maps: dict):
    n = numbers()
    s = StoryMap(gis.content.get(items["story"]), gis=gis) if "story" in items else StoryMap(gis=gis)
    items["story"] = s._item.id
    save_items(items)
    for res in s._properties.get("resources", {}).values():  # the library saves web scenes without the lighting
        d = res.get("data", {})  # date its own loader reads back
        if res.get("type") == "webmap" and "camera" in json.dumps(d.get("viewpoint", {})):
            d.setdefault("lightingDate", 1776790800000)
    for node in list(s.content_list)[1:]:  # keep the cover; rebuild everything after it
        if hasattr(node, "delete") and type(node).__name__ != "Navigation":
            node.delete()
    cover = s.content_list[0]
    cover.title = "Pipelines from Space"
    cover.summary = (
        "Can satellites see differences in the land along Texas pipelines, and at the spills on them? "
        "Fall 2026 class project: first results, not findings."
    )
    cover.byline = "GEOG 392 Group 10, Texas A&M University"
    cover.media = Image(str(FIG / "map_network_2026.png"))

    text(s, "The question", TextStyles.HEADING)
    text(
        s,
        "Texas has about 578,000 km of mapped pipelines on land (Railroad Commission of Texas). Building and "
        "maintaining a pipeline clears a strip of land over it, and a spill can kill the plants around it. We ask:",
    )
    bullets(
        s,
        [
            "<strong>Pipelines:</strong> is the land beside a pipeline less green than similar land nearby?",
            "<strong>Spills:</strong> is a reported spill associated with a change that satellites can see, and for how long?",
        ],
    )
    text(
        s,
        "This is our fall 2026 class project. The numbers below are first results from a student project, "
        "checked against our final slides; the final report is planned for December.",
        TextStyles.QUOTE,
    )

    text(s, "Data", TextStyles.HEADING)
    s.add(
        table(
            [
                ["Data", "Source", "Detail", "Years"],
                ["Pipelines", "Railroad Commission of Texas", "every mapped line", "2026"],
                [
                    "Spills",
                    "Federal PHMSA reports",
                    f"{SPILLS['reports']} reports, {SPILLS['events']} events, {SPILLS['sites']} places",
                    "2010-2026",
                ],
                [
                    "Sentinel-2",
                    "ESA, via Google Earth Engine",
                    "10 m (visible, near-infrared); 20 m (red edge, shortwave IR)",
                    "2018-2026",
                ],
                ["Landsat 5, 7, 8, 9", "USGS, via Google Earth Engine", "30 m", "2008-2026"],
                ["NAIP aerial photos", "USDA", "0.6-1 m", "2010-2024"],
                ["Land cover (NLCD)", "USGS", "30 m", "2021"],
                ["Ecoregions", "EPA Level III", "12 in Texas", "2013"],
            ]
        )
    )
    s.add(
        Gallery(
            [
                Image(str(ASSETS / "res_naip_true.png")),
                Image(str(ASSETS / "res_s2_10.png")),
                Image(str(ASSETS / "res_s2_20.png")),
                Image(str(ASSETS / "res_landsat_30.png")),
            ]
        ),
        caption="The same pipeline at four resolutions: an aerial photo (about 1 m), Sentinel-2 at 10 m and 20 m, and "
        "Landsat at 30 m. Resolution depends on the band, not just the satellite.",
        alt_text="Four square images of one pipeline right-of-way, from sharp aerial photo to coarse Landsat pixels.",
    )

    text(s, "Methods", TextStyles.HEADING)
    picture(
        s,
        ASSETS / "buffers_map.png",
        "One 1 km segment and its rings: the land within 50 m of the pipe (red) against matched land 500-1,000 m "
        "away with no pipeline within 500 m (green).",
        "Aerial photo of a pipeline with a red band along it and a green comparison band farther out.",
    )
    bullets(
        s,
        [
            "Cut every pipeline into 1 km segments; 296,191 of them (about half of the network) have clean land "
            "nearby to compare against, with no other pipeline within 500 m.",
            f"A segment counts in a spring only once its cleared strip is there (rule 1); {n['segments']} segments "
            "are measured in the Sentinel-2 springs and give the headline.",
            "Beside each segment: rings at 0-50, 50-100, 100-250 and 250-500 m. Comparison: a ring 500-1,000 m away, "
            "compared only with land of the same cover type (NLCD 2021; one land cover map serves every spring "
            "for now, so cover that changed before or after 2021 is matched less well).",
            "Every spring (March 1 to May 1), 2008-2026: a median image from Landsat (2008-2017, put on the "
            "Sentinel-2 scale) or Sentinel-2 (2018-2026), and NDVI (greenness) in each ring.",
            "Where several pipes share a corridor, each counts its share of the ground, so shared ground counts once.",
            "Spills: the spill site (rings at 0 to 25, 25 to 50, 50 to 100 and 100 to 200 m) against spots on the "
            "same line, before and after the spill, in the same images.",
        ],
    )
    s.add(
        Code(
            "# for each 1 km segment and spring: ring minus comparison ring, same land cover only\n"
            "gap = ndvi_near - ndvi_far            # negative = less green beside the pipe\n"
            "ground = length_m / lines_within_50m  # shared corridor ground counts once\n\n"
            "# statewide: the median gap as a share of the median greenness of the nearby land\n"
            "pct_less = -100 * wmedian(gap, ground) / wmedian(ndvi_far, ground)",
            Language.PYTHON,
        ),
        caption="The core of the measurement (simplified from analysis/ecoregion_bootstrap.py).",
    )

    text(s, "First results: pipelines", TextStyles.HEADING)
    text(
        s,
        f"Within 50 m of a pipeline the land is <strong>{n['pct']} less green</strong> than matched land nearby "
        f"(Sentinel-2, springs 2018-2026, per km of corridor ground; 95% interval {n['lo']}-{n['hi']}%). The median "
        f"gap is {n['pct']} of the median greenness of the nearby land. Lone pipes: {n['lone']}; corridors shared by "
        f"several pipes (another mapped line within 50 m): {n['shared']}. Counted per km of mapped pipe instead, it is "
        f"{n['pipe']}, the number in our first slides.",
    )
    text(s, "A tour of what the map shows", TextStyles.SUBHEADING)
    tour(s, maps, n)
    picture(
        s,
        FIG / "ecoregions (chart, labeled).png",
        "By ecoregion, as a share of each region's own greenness, with 95% intervals. Dry brush starts with little "
        "green, so the same gap is a bigger share there.",
        "Bar chart of % less green by ecoregion, highest in the Southern Texas Plains and lowest in the Blackland "
        "Prairies, with 95% intervals.",
    )

    text(s, "Every spring since 2008", TextStyles.HEADING)
    m = Map(maps["map_time"])
    s.add(
        m,
        caption="Press play: the gap in each hexagon, spring by spring, 2008-2026 (Landsat before 2018, put on the "
        "Sentinel-2 scale).",
        alt_text="Interactive hexagon map of Texas with a time slider from 2008 to 2026.",
    )
    m.time_slider = True
    picture(
        s,
        FIG / "every spring 2008-2026 (chart).png",
        "A gap shows up in every spring since 2008 (per km of corridor ground; Landsat put on the Sentinel-2 scale "
        "by ecoregion). The gap is steady. It grows in green springs; there is no clear trend once that and the "
        "2018 change from Landsat to Sentinel-2 are counted.",
        "Line chart of the beside-pipe gap each spring from 2008 to 2026, always below zero.",
    )

    text(s, "Where and when: space-time patterns", TextStyles.HEADING)
    text(
        s,
        "From Esri's Spatial Data Science course, run in ArcGIS Pro: a space-time cube of the hexagons over all 19 "
        "springs, Emerging Hot Spot Analysis (Gi* through time, after Getis and Ord 1992 and Ord and Getis 1995: is "
        "a pattern new, persistent or fading?), Change Point Detection (since when?), Cluster and Outlier Analysis "
        "(Local Moran's I, after Anselin 1995: which places are unlike their neighbors?), and our adaptation of Gi* "
        "along each pipeline. These are exploratory: they show where to look and do not change the numbers above.",
    )
    s.add(
        Map(maps["scene_cube"]),
        caption="The space-time cube in 3D: each slab is a hexagon that was a hot (red) or cold (blue) spot that "
        "spring, 2008 at the bottom to 2026 at the top. Drag to turn it.",
        alt_text="3D scene of Texas with stacks of red and blue hexagon slabs rising over South Texas, the Edwards "
        "Plateau and East Texas.",
    )
    hb = n["hot_by"]
    bullets(
        s,
        [
            f"<strong>{n['strong_hot']} hexagons are hot in most springs</strong> (at the tool's 90% level; it has "
            f"no false discovery rate option): {hb.get('Southern Texas Plains', 0)} "
            f"in the Southern Texas Plains, {hb.get('Edwards Plateau', 0)} on the Edwards Plateau and "
            f"{hb.get('South Central Plains', 0)} in the East Texas pine country (South Central Plains). The Chihuahuan "
            f"Deserts have the second largest share but {hb.get('Chihuahuan Deserts', 0)} hexagons hot in most springs, "
            "which we have not explained yet.",
            "Cold patterns (small or no gap) gather in farm country, where fields reach the pipe on both sides.",
            f"Hot stretches along single pipelines (95% level, false discovery rate): {n['hot_km']} km, the largest share on the {n['hot_al_region']} "
            f"({n['hot_al_km']} km, {n['hot_al_share']} of its tested segments).",
            f"The switch from Landsat to Sentinel-2 in 2018 does not stand out as a change point ({n['cp2018']} "
            f"hexagons, against {n['cpmed']} in the median spring and {n['cpmax']} in {n['cpmax_year']}); the busiest springs are 2019-2021, which we plan to "
            "check against rainfall.",
        ],
    )
    s.add(
        Map(maps["map_patterns"]),
        caption="Explore: emerging hot spots, 2008-2026; turn on the second layer for clusters and outliers.",
        alt_text="Interactive hexagon map of Texas colored by hot and cold spot patterns.",
    )

    text(s, "First results: spills", TextStyles.HEADING)
    s.add(
        Map(maps["map_spills"]),
        caption=f"Explore: every reported spill since 2010 ({SPILLS['reports']} reports at {SPILLS['sites']} places) by "
        "where it stands in our tests. "
        "Zoom in and turn on the imagery layers to look at a site.",
        alt_text="Interactive map of reported pipeline spills in Texas colored by test group.",
    )
    text(s, f"{SPILLS['headline']} {SPILLS['typical']} {SPILLS['rings']}")
    picture(
        s,
        FIG / "spills by distance (chart).png",
        "How the greenness gap at spills fades with distance from the spill.",
        "Chart of % less green against distance from the spill, largest near the spill and near zero by 100 m.",
    )
    text(
        s, f"{SPILLS['h2']} Spills are visible as a group, not one at a time: a small spill is a few satellite pixels."
    )
    s.add(
        Swipe([Image(str(FIG / "S057_naip_A.png")), Image(str(FIG / "S057_naip_B.png"))]),
        caption="Swipe: a 7-barrel spill under East Texas forest (April 2020), aerial photos November 2018 (before) and "
        "November 2020 (after). The track is repair or clean-up; the photo cannot tell which.",
        alt_text="Before and after aerial photos of a forested spill site; the after photo shows a cleared track.",
    )
    text(s, f"{SPILLS['photo']} {SPILLS['photos']} {SPILLS['every']}")

    text(s, "How we checked ourselves", TextStyles.HEADING)
    bullets(
        s,
        [
            "Five automated review passes by AI agents over every stage, from the pipeline map to the slides; every "
            "published number "
            "re-ran exactly from the saved tables.",
            "Intervals resample whole pipeline systems and, separately, 25 km blocks of land (nearby pipes are "
            "alike within about 5 km); we report the wider.",
            "The headline was re-estimated every defensible way, a multiverse analysis (Steegen et al. 2016) shown "
            "as a specification curve (Simonsohn, Simmons and Nelson 2020): 72 ways on every pipeline (means, medians, robust estimators, both "
            "ways of counting shared corridors) gave 1.4 to 3.3%, every estimate the same sign.",
            "The H2 rule was written down before its tests ran (Oct 18), and H2 was not supported (an "
            "intersection-union rule, Berger 1982, which needs no further adjustment; the secondary indices use "
            "Holm's adjustment, Holm 1979). The headline weighting changed from per km of mapped pipe to per km of "
            "corridor ground on Oct 21, after our first slides, so the 2.2% is kept beside it. The H3 rule was "
            "revised after an automated review pass by AI agents on the first run (the first rule gives the same "
            "verdicts), and the "
            "fake-spill control was changed on Oct 21 before the rerun; no verdict changed.",
        ],
    )

    text(s, "Next steps", TextStyles.HEADING)
    bullets(
        s,
        [
            "<strong>Done:</strong> the spill photo check (31 spills). <strong>Not done for the class:</strong> a "
            "measure of the cleared strip itself (the 1.8% is the average over a 100 m wide band, and the strip "
            "inside it is narrower) and a re-measure of lines stored in several parts.",
            "<strong>Dates:</strong> TxGIS Day talk November 17, final report December 6.",
        ],
    )
    s.add(Separator())
    text(
        s,
        "Team: GEOG 392/676 Group 10, Texas A&M University, fall 2026. Built in Python, Google Earth Engine "
        "and ArcGIS Pro.",
    )
    s.credits(content=CREDITS, attribution="GEOG 392 Group 10")
    s.save(title="Pipelines from Space", tags=TAGS, access="private", publish=False)
    try:  # publish (still private) through the signed-in session
        r = gis._session.post(url=s._url + "/publish", data={"f": "json"})
        print("publish:", r.status_code, r.text[:120])
    except Exception as e:
        print("publish failed, saved as a draft:", e)
    item = gis.content.get(items["story"])
    describe(
        item,
        "Pipelines from Space",
        "Can satellites see differences in the land along Texas pipelines? GEOG 392 Group 10, "
        "fall 2026 class project (first results).",
        f"<p>{CREDITS}</p><p>{TERMS}</p>",
    )
    try:
        item.move(FOLDER)
    except Exception:
        pass
    return item


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gis = GIS("pro")
    try:
        gis.content.folders.create(FOLDER)
    except Exception:
        pass  # it exists
    items = load_items()
    if "--keep-layers" in sys.argv and "layers2" in items:
        urls = {lyr.properties.name: lyr.url for lyr in gis.content.get(items["layers2"]).layers}
    else:
        urls = layers(gis, items)
    maps = webmaps(gis, items, urls)
    item = story(gis, items, maps)
    print(
        json.dumps(
            {
                "story": f"https://storymaps.arcgis.com/stories/{item.id}/edit",
                "layers": urls,
                "maps": {k: v.homepage for k, v in maps.items()},
                "access": item.access,
            }
        )
    )


if __name__ == "__main__":
    main()
