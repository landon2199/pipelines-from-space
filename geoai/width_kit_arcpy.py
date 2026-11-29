"""Width check kit, part 2 (ArcGIS Pro's Python): a file geodatabase and an ArcGIS Pro project per booklet.

Called by width_kit.py with: <kit folder> <staging GeoPackage>. For each booklet folder (Booklet A1 ...):
  Width check A1.gdb: domains (Strip: Yes/No/Unsure; Sure: 1/2/3); transects (the fixed lines, with Strip, Sure and
  Notes to fill in); pipeline (the mapped line); edges (empty points, where the teammate clicks the strip's edges).
  Width check A1.aprx: one map, NAD83(2011) Texas Centric Albers (EPSG:6579): the photos in a group, the pipeline
  dashed, transects yellow and labeled, edges magenta; a bookmark per strip (W ids in booklet order).
"""

import shutil
import sys
from pathlib import Path

import arcpy

BLANK = Path(r"C:\Program Files\ArcGIS\Pro\Resources\ArcToolBox\Services\routingservices\data\Blank.aprx")
SR = arcpy.SpatialReference(6579)
BOOKMARK_SCALE = 1500


def symbol(layer, rgb, width=None, size=None, dashed=False):
    sym = layer.symbology
    s = sym.renderer.symbol
    s.color = {"RGB": rgb + [100]}
    if width is not None:
        s.width = width
    if size is not None:
        s.size = size
    layer.symbology = sym
    if dashed:
        cim = layer.getDefinition("V3")
        stroke = cim.renderer.symbol.symbol.symbolLayers[0]
        dash = arcpy.cim.CreateCIMObjectFromClassName("CIMGeometricEffectDashes", "V3")
        dash.dashTemplate = [6, 4]
        stroke.effects = [dash]
        layer.setDefinition(cim)


def build(folder: Path, booklet: str, stage: Path):
    gdb = folder / f"Width check {booklet}.gdb"
    if gdb.exists():
        shutil.rmtree(gdb)
    arcpy.management.CreateFileGDB(str(folder), gdb.name)
    arcpy.management.CreateDomain(str(gdb), "StripAnswer", "Cleared strip, top to bottom?", "TEXT", "CODED")
    for v in ("Yes", "No", "Unsure"):
        arcpy.management.AddCodedValueToDomain(str(gdb), "StripAnswer", v, v)
    arcpy.management.CreateDomain(str(gdb), "HowSure", "How sure?", "SHORT", "CODED")
    for v, d in ((1, "1 = guess"), (2, "2 = fairly sure"), (3, "3 = very sure")):
        arcpy.management.AddCodedValueToDomain(str(gdb), "HowSure", v, d)

    tr = str(gdb / "transects")
    arcpy.conversion.ExportFeatures(f"{stage}\\main.transects", tr, where_clause=f"booklet = '{booklet}'")
    arcpy.management.AddField(
        tr, "Strip", "TEXT", field_length=8, field_alias="Cleared strip?", field_domain="StripAnswer"
    )
    arcpy.management.AddField(tr, "Sure", "SHORT", field_alias="How sure?", field_domain="HowSure")
    arcpy.management.AddField(tr, "Notes", "TEXT", field_length=255)
    ids = sorted({r[0] for r in arcpy.da.SearchCursor(tr, ["W_id"])})
    order = sorted(((r[1], r[0]) for r in arcpy.da.SearchCursor(tr, ["W_id", "photo_no"])))
    id_list = ",".join(f"'{i}'" for i in ids)
    arcpy.conversion.ExportFeatures(
        f"{stage}\\main.pipelines", str(gdb / "pipeline"), where_clause=f"W_id IN ({id_list})"
    )
    arcpy.management.CreateFeatureclass(str(gdb), "edges", "POINT", spatial_reference=SR)
    arcpy.management.AddField(str(gdb / "edges"), "Notes", "TEXT", field_length=255)

    aprx_path = folder / f"Width check {booklet}.aprx"
    shutil.copy(BLANK, aprx_path)
    aprx = arcpy.mp.ArcGISProject(str(aprx_path))
    for m in aprx.listMaps():
        aprx.deleteItem(m)
    m = aprx.createMap(f"Width check {booklet}", "MAP")
    m.spatialReference = SR
    group = m.createGroupLayer("NAIP photos")
    for w in sorted((folder / "photos").glob("W*.tif")):
        lyr = m.addDataFromPath(str(w))
        m.addLayerToGroup(group, lyr)
        m.removeLayer(lyr)
    pipe = m.addDataFromPath(str(gdb / "pipeline"))
    pipe.name = "Mapped pipeline"
    symbol(pipe, [255, 215, 0], width=1.5, dashed=True)
    tl = m.addDataFromPath(tr)
    tl.name = "Transects (measure here)"
    symbol(tl, [0, 229, 255], width=1.2)
    tl.showLabels = True
    lc = tl.listLabelClasses()[0]
    lc.expression = "$feature.W_id"
    ed = m.addDataFromPath(str(gdb / "edges"))
    ed.name = "Edges (click here)"
    symbol(ed, [197, 27, 125], size=8)
    # a bookmark per strip, in booklet order, centred on the measuring spot
    cim = m.getDefinition("V3")
    marks = []
    centers = {r[0]: r[1] for r in arcpy.da.SearchCursor(tr, ["W_id", "SHAPE@XY"])}
    for _, w in order:
        bm = arcpy.cim.CreateCIMObjectFromClassName("CIMBookmark", "V3")
        cam = arcpy.cim.CreateCIMObjectFromClassName("CIMViewCamera", "V3")
        cam.x, cam.y = centers[w]
        cam.scale = BOOKMARK_SCALE
        cam.pitch = -90
        bm.camera = cam
        bm.name = w
        bm.mapURI = cim.uRI
        marks.append(bm)
    cim.bookmarks = marks
    m.setDefinition(cim)
    aprx.save()
    del aprx
    print(f"  {booklet}: {len(ids)} strips, {len(marks)} bookmarks -> {aprx_path.name}")


def main(kit: Path, stage: Path):
    arcpy.env.overwriteOutput = True
    for folder in sorted(kit.glob("Booklet A*")):
        build(folder, folder.name.split()[-1], stage)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
