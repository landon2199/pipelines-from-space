"""AG-11 and DB3 (Nov 21, 2026): one-off update of the private web map 187a8f6e and the dashboard item summary.
Backs up both JSONs to dashboard\backup_2026-11-21 first. GIS("pro") only; items stay PRIVATE; nothing is shared.
- Web map: county layer on and hexagons off by default (the dashboard map shows counties, so readers click a county
  with no setup); story blocks set their own layer visibility in build_storymap.py, so the story maps do not change.
- Spill symbols differ by size and fill, not colour only: tested = large dark red dot with a light halo; natural land
  but not testable = red ring; left out = small grey dots.
- AG9 (Nov 22): county and hexagon base symbols made transparent so the legend shows no empty box.
- AG1a (Nov 22): county pop-up title no longer repeats "County".
- BM1 (Nov 22): basemap restyle (grey base + faint hillshade, no label layer on top, softer ecoregion lines).
- Dashboard summary said "springs 2008-2026"; its layers are springs 2018-2026 (pop-ups), so it now says so.
Items: GEOG392_WEBMAP_ID and GEOG392_DASHBOARD_ID (defaults: the author's) point it at your own."""

import json
import os
import sys
from pathlib import Path
from arcgis.gis import GIS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

D = config.PUBLISH / "storymap_2026" / "dashboard"
g = GIS("pro")
wm = g.content.get(os.environ.get("GEOG392_WEBMAP_ID", "187a8f6e9d684a68a3a8e4250d380e0a"))
db = g.content.get(os.environ.get("GEOG392_DASHBOARD_ID", "a5fc98dffce047f6986ed16dd290b3c0"))
assert wm.access == "private" and db.access == "private"
j = wm.get_data()
bk = D / "backup_2026-11-21"
bk.mkdir(parents=True, exist_ok=True)
if not (bk / "webmap_187a8f6e_before.json").exists():
    json.dump(j, open(bk / "webmap_187a8f6e_before.json", "w"), indent=1)
    json.dump({"snippet": db.snippet}, open(bk / "dashboard_a5fc98df_snippet_before.json", "w"), indent=1)
for L in j["operationalLayers"]:
    if L["id"] == "counties":
        L["visibility"] = True
    if L["id"] == "hexagons":
        L["visibility"] = False
    if L["id"] == "spills":
        for u in L["layerDefinition"]["drawingInfo"]["renderer"]["uniqueValueInfos"]:
            s = u["symbol"]
            if u["value"].startswith("Tested"):
                s.update(
                    size=8,
                    color=[122, 31, 31, 255],  # MZ1 Nov 22: was 11, crowded Texas on phones
                    outline={"type": "esriSLS", "style": "esriSLSSolid", "color": [250, 249, 246, 255], "width": 1.2},
                )
            elif u["value"].startswith("Natural land"):
                s.update(
                    size=7,
                    color=[255, 255, 255, 0],  # was 9
                    outline={"type": "esriSLS", "style": "esriSLSSolid", "color": [122, 31, 31, 255], "width": 1.6},
                )
            else:
                s.update(size=4)  # was 5
                s["outline"].update(width=0.5)
    # AG9 (Nov 22): the legend drew the base symbol (pale fill) as an empty box above the colour ramp. The ramp
    # stops carry their own colour and alpha, so a fully transparent base fill and outline hides the box only.
    if L["id"] in ("counties", "hexagons"):
        bs = L["layerDefinition"]["drawingInfo"]["renderer"]["symbol"]
        bs["color"] = [247, 247, 247, 0]
        bs["outline"]["color"] = [255, 255, 255, 0]
    # AG1a (Nov 22): the county field already ends in "County", so the pop-up title read "Pecos County County".
    if L["id"] == "counties":
        from arcgis.features import FeatureLayer

        names = [
            f.attributes["county"]
            for f in FeatureLayer(L["url"], g).query(out_fields="county", return_geometry=False).features
        ]
        assert names and all(n.endswith(" County") for n in names), [n for n in names if not n.endswith(" County")][:5]
        L["popupInfo"]["title"] = L["popupInfo"]["title"].replace("{county} County:", "{county}:")
        print("counties:", len(names), "| title:", L["popupInfo"]["title"])
# Zoom out (Nov 22): the starting view was Texas's exact outline, so the dashboard
# map on a phone cut off El Paso and the Panhandle. ~20% margin (10% kept the phone crop): maps zoom in 2x steps, and 30% jumped the phone view out to the whole US.
j["initialState"] = {
    "viewpoint": {
        "targetGeometry": {
            "xmin": -11877790 - 295000,
            "ymin": 2974331 - 282000,
            "xmax": -10408372 + 295000,
            "ymax": 4383498 + 282000,
            "spatialReference": {"wkid": 102100, "latestWkid": 3857},
        }
    }
}
# BM1 (Nov 22): Light Gray Canvas alone is flat grey with city labels drawn
# ON TOP of our data. Now: grey base + Esri World Hillshade multiplied over it at 35% (terrain texture), the
# reference label layer dropped, ecoregion outlines thin solid soft grey, their labels smaller and grey.
if not (bk / "webmap_187a8f6e_before_BM1.json").exists():
    json.dump(wm.get_data(), open(bk / "webmap_187a8f6e_before_BM1.json", "w"), indent=1)
base = [l for l in j["baseMap"]["baseMapLayers"] if l.get("id") == "gray_vec_base"]
assert len(base) == 1, j["baseMap"]
j["baseMap"] = {
    "title": "Light Gray Canvas with hillshade",
    "baseMapLayers": base
    + [
        {
            "id": "hillshade",
            "title": "World Hillshade",
            "layerType": "ArcGISTiledMapServiceLayer",
            "url": "https://services.arcgisonline.com/arcgis/rest/services/Elevation/World_Hillshade/MapServer",
            "visibility": True,
            "opacity": 0.35,
            "blendMode": "multiply",
        }
    ],
}
for L in j["operationalLayers"]:
    if L["id"] == "ecoregions":
        di = L["layerDefinition"]["drawingInfo"]
        di["renderer"]["symbol"]["outline"] = {
            "type": "esriSLS",
            "style": "esriSLSSolid",
            "color": [120, 115, 110, 170],
            "width": 0.75,
        }
        ts = di["labelingInfo"][0]["symbol"]
        ts.update(color=[95, 90, 86, 255], haloColor=[250, 249, 246, 220], haloSize=1)
        ts["font"]["size"] = 8
if not (bk / "webmap_187a8f6e_before_zoom.json").exists():
    json.dump(wm.get_data(), open(bk / "webmap_187a8f6e_before_zoom.json", "w"), indent=1)
if not (bk / "webmap_187a8f6e_before_AG9.json").exists():
    json.dump(wm.get_data(), open(bk / "webmap_187a8f6e_before_AG9.json", "w"), indent=1)
print("web map update:", wm.update(data=json.dumps(j)), "| access:", wm.access)
new_snip = db.snippet.replace("springs 2008-2026", "springs 2018-2026")
print("dashboard snippet update:", db.update(item_properties={"snippet": new_snip}), "|", new_snip[:140])
