"""Fill the private Dashboards item (default a5fc98dffce047f6986ed16dd290b3c0, created in the Dashboards web app on
Nov 18). Starts from the definition the app saved (dashboard_saved_by_app.json: one map element) and adds the header,
the hero text panel and the layout. Run with ArcGIS Pro's python; GIS("pro") only. The item stays PRIVATE.
Items: GEOG392_DASHBOARD_ID and GEOG392_WEBMAP_ID (defaults: the author's) point it at your own."""

import copy
import json
import os
import sys
from pathlib import Path
from arcgis.gis import GIS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

D = config.PUBLISH / "storymap_2026" / "dashboard"
D.mkdir(parents=True, exist_ok=True)
ITEM = os.environ.get("GEOG392_DASHBOARD_ID", "a5fc98dffce047f6986ed16dd290b3c0")
WEBMAP = os.environ.get("GEOG392_WEBMAP_ID", "187a8f6e9d684a68a3a8e4250d380e0a")
base = json.load(open(D / "dashboard_saved_by_app.json"))
d = copy.deepcopy(base)
v = d["desktopView"]
mapw = next(w for w in v["widgets"] if w["type"] == "mapWidget")

HERO = """<div style="font-family:'Avenir Next','Segoe UI',sans-serif;color:#1C1917;padding:4px 10px">
<p style="color:#4A4542;font-size:14px;margin:0">Texas pipelines, springs 2018&ndash;2026, per km of corridor ground</p>
<p style="color:#b2182b;font-size:56px;font-weight:700;line-height:1.0;margin:4px 0">1.76%</p>
<p style="font-size:16px;margin:0 0 8px 0">less green within 50 m of the pipe than matched land 500&ndash;1,000 m away. First results: an association, not a cause.</p>
<hr style="border:0;border-top:1px solid #e4e1db">
<p style="font-size:15px"><b>Find your county.</b> Click your county on the map. Red means less green beside the pipe; blue means greener.</p>
<p style="font-size:15px"><b>What is left out.</b> About half of the mapped pipe is not in these numbers: crowded oilfields with no clean land nearby, and pieces under 1 km.</p>
<p style="color:#4A4542;font-size:12px">Data: Texas Railroad Commission pipelines; Sentinel-2 (ESA) through Google Earth Engine; EPA Level III ecoregions; PHMSA spill reports. GEOG 392 Group 10, Texas A&amp;M University.</p>
</div>"""

hero = {
    "id": "b7e1f0d2-1c4a-4e8e-9a51-6f0f2c1a0001",
    "dashboardItemType": "widget",
    "type": "richTextWidget",
    "name": "The gap in one number",
    "text": HERO,
    "noDataState": {},
    "showLastUpdate": False,
}
v["widgets"] = [hero, mapw]
v["layout"] = {
    "type": "dockingLayout",
    "rootElement": {
        "type": "stackLayoutElement",
        "orientation": "col",
        "width": 1,
        "height": 1,
        "elements": [
            {"type": "itemLayoutElement", "id": hero["id"], "width": 0.3, "height": 1},
            {"type": "itemLayoutElement", "id": mapw["id"], "width": 0.7, "height": 1},
        ],
    },
}
v["header"] = {
    "dashboardItemType": "panel",
    "type": "header",
    "title": "Pipelines from Space",
    "subtitle": "How much less green is the land beside Texas pipelines?",
    "subtitlePlacement": "sameLine",
    "titleTextColor": "#ffffff",
    "textColor": "#ffffff",
    "backgroundColor": "#500000",
    "logoSize": "small",
    "backgroundImageSizing": "fit-height",
    "normalBackgroundImagePlacement": "left",
    "horizontalBackgroundImagePlacement": "top",
    "showSignOutMenu": False,
    "showMargin": True,
    "menuContents": [],
}
# DB5 (Nov 22): on a phone the side-by-side layout squeezed the text into a narrow column. A mobile view stacks the
# same text above the map (same words; only the big number is smaller so it fits one line).
m_hero = dict(
    copy.deepcopy(hero),
    id="b7e1f0d2-1c4a-4e8e-9a51-6f0f2c1a0002",
    text=HERO.replace("font-size:56px", "font-size:44px"),
)
m_map = dict(copy.deepcopy(mapw), id=mapw["id"][:-4] + "m001")
d["mobileView"] = {
    "type": "mobile",
    "widgets": [m_hero, m_map],
    "header": copy.deepcopy(v["header"]),
    "settings": copy.deepcopy(v.get("settings", {})),
    "layout": {
        "type": "dockingLayout",
        "rootElement": {
            "type": "stackLayoutElement",
            "orientation": "row",
            "width": 1,
            "height": 1,
            "elements": [
                {"type": "itemLayoutElement", "id": m_hero["id"], "width": 1, "height": 0.5},
                {"type": "itemLayoutElement", "id": m_map["id"], "width": 1, "height": 0.5},
            ],
        },
    },
}
json.dump(d, open(D / "dashboard_definition.json", "w"), indent=1)
g = GIS("pro")
it = g.content.get(ITEM)
print("update:", it.update(data=json.dumps(d)), "| access:", it.access)
# thumbnails for the dashboard and its web map (DB2): 3:2 crop of the statewide hexagon map, 600 x 400
from PIL import Image as PImage

FIG = config.PUBLISH / "storymap_2026" / "figures"
th = FIG / "thumb_dashboard.jpg"
PImage.open(FIG / "cover_hexagon_map.png").convert("RGB").crop((275, 335, 2045, 1515)).resize(
    (600, 400), PImage.LANCZOS
).save(th, quality=88)
print("dashboard thumbnail:", it.update(thumbnail=str(th)))
print("web map thumbnail:", g.content.get(WEBMAP).update(thumbnail=str(th)))
