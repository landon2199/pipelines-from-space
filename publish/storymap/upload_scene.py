"""Upload scene_407.slpk and publish a private hosted scene layer (approved Nov 18, 2026).
Run: <ArcGIS Pro python> upload_scene.py
Writes scene_item.json with the item ids. Rerun-safe: reuses items listed there."""

import json
import sys
from pathlib import Path
from arcgis.gis import GIS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

HERE = config.PUBLISH / "storymap_2026" / "lidar" / "scene"
REC = HERE / "scene_item.json"
gis = GIS("pro")
print("signed in as", gis.users.me.username)
rec = json.loads(REC.read_text()) if REC.exists() else {}
pkg = gis.content.get(rec["slpk"]) if rec.get("slpk") else None
if pkg is None:
    pkg = gis.content.add(
        {
            "type": "Scene Package",
            "title": "407 forest crossing lidar points (Green Gap)",
            "tags": "lidar,3DEP,pipeline,Texas",
            "snippet": "USGS 3DEP lidar, 1 km of a pipeline crossing in East Texas forest, thinned to 4 pts/m2.",
        },
        data=str(HERE / "scene_407.slpk"),
        folder="GEOG 392 Group 10",
    )
    rec["slpk"] = pkg.id
    REC.write_text(json.dumps(rec, indent=2))
print("package", pkg.id, pkg.access, round((pkg.size or 0) / 1e6, 2), "MB")
lyr = gis.content.get(rec["layer"]) if rec.get("layer") else None
if lyr is None:
    lyr = pkg.publish()
    rec["layer"] = lyr.id
    REC.write_text(json.dumps(rec, indent=2))
print("layer", lyr.id, lyr.type, lyr.access, lyr.url)

# --- private web scene, camera looking northeast along the strip (segment chord bearing about 48 deg) ---
scene = {
    "operationalLayers": [
        {
            "id": "scene407",
            "title": "Lidar points, colored by height above ground (0 to 25 m)",
            "layerType": "PointCloudLayer",
            "url": lyr.url + "/layers/0",
            "itemId": lyr.id,
            "visibility": True,
            "layerDefinition": {
                "drawingInfo": {
                    "renderer": {
                        "type": "pointCloudRGBRenderer",
                        "field": "RGB",
                        "pointsPerInch": 25,
                        "pointSizeAlgorithm": {"type": "pointCloudSplatAlgorithm", "minSize": 2, "scaleFactor": 1},
                    }
                }
            },
        }
    ],
    "baseMap": {
        "id": "lightgray",
        "title": "Light Gray Canvas",
        "baseMapLayers": [
            {
                "id": "lg",
                "title": "World Light Gray Base",
                "layerType": "ArcGISTiledMapServiceLayer",
                "url": "https://services.arcgisonline.com/arcgis/rest/services/Canvas/World_Light_Gray_Base/MapServer",
            }
        ],
    },
    "ground": {
        "layers": [
            {
                "id": "elev",
                "title": "Terrain3D",
                "layerType": "ArcGISTiledElevationServiceLayer",
                "url": "https://elevation3d.arcgis.com/arcgis/rest/services/WorldElevation3D/Terrain3D/ImageServer",
            }
        ],
        "navigationConstraint": {"type": "stayAbove"},
    },
    "heightModelInfo": {"heightModel": "gravity_related_height", "heightUnit": "meter"},
    "initialState": {
        "environment": {
            "lighting": {
                "type": "sun",
                "datetime": 1776870000000,
                "displayUTCOffset": -5,
                "directShadowsEnabled": True,
            },
            "atmosphereEnabled": True,
            "starsEnabled": False,
        },
        "viewpoint": {
            "camera": {
                "position": {"x": -94.909095, "y": 30.495058, "z": 180, "spatialReference": {"wkid": 4326}},
                "heading": 48,
                "tilt": 76,
            }
        },
    },
    "spatialReference": {"wkid": 102100, "latestWkid": 3857},
    "viewingMode": "global",
    "version": "1.27",
    "authoringApp": "ArcGIS Python API",
    "authoringAppVersion": "2.4.3",
}
ws = gis.content.get(rec["webscene"]) if rec.get("webscene") else None
props = {
    "title": "407 forest crossing (lidar, Green Gap)",
    "tags": "lidar,3DEP,pipeline,Texas",
    "snippet": "One kilometre of a pipeline crossing in East Texas forest in USGS 3DEP lidar points, colored by height above ground.",
    "text": json.dumps(scene),
}
if ws is None:
    ws = gis.content.add(dict(props, type="Web Scene"), folder="GEOG 392 Group 10")
    rec["webscene"] = ws.id
    REC.write_text(json.dumps(rec, indent=2))
else:
    ws.update(item_properties=props)
print("web scene", ws.id, ws.type, ws.access)
for i in (pkg, lyr, ws):
    assert gis.content.get(i.id).access == "private", i.id
print("all private")
