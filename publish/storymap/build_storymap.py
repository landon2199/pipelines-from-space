"""Build the PRIVATE draft StoryMap "The Green Gap" (2026 competition) from story_text.md (v4 block layout, Nov 19;
v5 people section, Nov 20: section 9 is a 3-slide sidecar, fig12 + fig10 + fig11, then SVI text and the dashboard).

Runs in ArcGIS Pro's Python (signed-in Pro credentials, GIS("pro"); no password handled):
  <ArcGIS Pro python> "<this file>" [--dry-run]
Items: GEOG392_WEBMAP_ID, GEOG392_WEBSCENE_ID, GEOG392_DASHBOARD_ID and GEOG392_PORTAL_URL (defaults: the author's).
Saves as a DRAFT (not published), access private, folder "GEOG 392 Group 10". Writes the item id to story_item.json;
a rerun updates that same item instead of making a new one.
v4 section numbers: 2 network + opener swipe, 3 method, 5 web map, 7 band chart, 8 greener + hot spots, 9 people +
dashboard, 10 lidar + 3D scene, 11 spills + spill map, 13 timeline, 14 credits.
"""

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

HERE = config.PUBLISH / "storymap_2026"  # figures, story_text.md and item ids (project folder)
# The ArcGIS Online items the story uses. The defaults are the project author's private items; point the script at
# your own with these environment variables (the StoryMap item itself is recorded in story_item.json; without that
# file a new draft is made).
WEBMAP = os.environ.get("GEOG392_WEBMAP_ID", "187a8f6e9d684a68a3a8e4250d380e0a")
# private web scene of scene_407.slpk (made by upload_scene.py)
WEBSCENE = os.environ.get("GEOG392_WEBSCENE_ID", "7d1cddd23fe940b5a511a585c40b7ba9")
PORTAL = os.environ.get("GEOG392_PORTAL_URL", "https://tamu.maps.arcgis.com").rstrip("/")
DASHBOARD_ID = os.environ.get("GEOG392_DASHBOARD_ID", "a5fc98dffce047f6986ed16dd290b3c0")
DASHBOARD = f"{PORTAL}/apps/dashboards/{DASHBOARD_ID}"
SKIP = (
    "**Block:**",
    "**Map ",
    "**Alt text",
    "**Caption",
    "[Sources",
    "[LANDON",
    "[PENDING",
    "**Byline",
    "**Title:**",
    "**Subtitle:**",
    "---",
    "Navigation labels",
)
TX_C = (-11143081, 3678914)  # centre of Texas, Web Mercator
TEXAS = {
    "xmin": TX_C[0] - 1300000,
    "ymin": TX_C[1] - 925000,
    "xmax": TX_C[0] + 1300000,
    "ymax": TX_C[1] + 925000,
    "spatialReference": {"wkid": 102100, "latestWkid": 3857},
}
# Nov 22: zoomed out after reviewing the 2024-2025 competition winners, which store each map
# as viewPlacement "extent" + centre + zoom, and frame a region at about 2x its size (Pacheco Pass: 2,700 km for
# California, zoom 5-6). Texas is ~1,470 km (Mercator) wide, so the frame is 2,600 x 1,850 km Mercator: Texas fills
# about 60% of the width, with neighbouring states, Mexico and the Gulf as context. Was Texas + 15% (Nov 20).
F = "figures/"
L = "lidar/figures/"
# sidecar sections: one media per slide ("map" = the web map; else a path under HERE)
SIDECARS = {
    2: [
        F + "fig0_network.jpg",
        "swipe",
        F + "fig9_opener_springs.png",
    ],  # fig0: orientation map, make_cover_network.py orient (VR-2, Nov 23; was the plain network map, RB2)
    4: [F + "fig2a_map_that_could_lie.png", F + "fig2b_map_that_could_lie.png", F + "fig2c_map_that_could_lie.png"],
    6: [F + "fig3_ecoregions.png", F + "fig4_springs.png"],
    8: [F + "fig7_greener_hexagons.png", F + "fig5_emerging_hot_spots.png"],
    9: [
        F + "fig12_people_near.png",
        F + "fig10_people_income.png",
        F + "fig11_land_value.png",
    ],  # v5 people; text + dashboard follow
    10: [
        L + "373-001039-35-2-0.png",
        "scene",
        L + "323-000084-31-1-0.png",
    ],  # slide 2: live 3D lidar scene (still: lidar/scene/preview_407.jpg)
}
IMAGES = {3: [F + "fig1_ring_diagram.png"], 7: [F + "fig8_band_signature.png"]}
# Nov 21 (RR-10): docked sidecars showed charts as a ~150 px strip on phone with no way to enlarge them, so the
# SIDECARS sections are built as text + inline image blocks instead. False restores the docked sidecars.
INLINE = True
# Nov 23 (VR-4, hybrid layout): sidecars only where the map changes in place. Section 4 (the three
# classification maps) stays a docked sidecar even with INLINE; section 5's web map becomes a one-slide docked
# sidecar (map stays put while its text scrolls). Phones show these two as a short strip; all other charts stay
# inline. Empty set = every chart inline again (the Nov 21 layout).
KEEP_SIDECAR = {4, 5}
# Nov 23 night, staged behind switches until approved (STORYMAP_LEGEND_CAPTIONS_DECISIONS_2026-11-23.md):
# VR-6: legend image under the section 5 text in its docked slide (D1), and the web map's own legend as a button on
# the section 5 and 11 maps (D1/D2; legendPinned stays False so it never covers the phone map).
LEGEND_PANEL = {5: F + "legend_gap_ramp.png"}  # approved Nov 24 (D1)
LEGEND_ALT = (
    "Legend: land within 50 m of the pipe vs matched land. 8% or more greener, 4% greener, "
    "no difference, 4% less green, 8% or more less green."
)  # the legend's own labels, read out
LEGEND_BUTTON = True  # approved Nov 24 (D1, D2)
# VR-17 (D3): docked sidecars do not draw media captions, so the section 5 map's "Source: ..." sentence is moved into
# its slide panel as the last paragraph, unchanged.
PANEL_SOURCE = True  # approved Nov 24 (D3)
# desktop block width per image (phones are always full width). Empty since AG-10 (Nov 21): the lidar profiles are
# now 4:3 like the other charts, so every image uses the standard width. Never use "small" (it breaks the viewer).
# Do not use "small": the API docs list it, but the viewer then refuses the whole story ("There was a problem
# accessing this item", Nov 21 render check).
SIZES = {}
# cover image (CV3, Nov 22: a Texas map in place of the lidar image): every
# pipeline as glowing gold lines over shaded terrain, from make_cover_network.py texas. Was cover_lidar_407.jpg (CV1).
COVER = "cover_texas_network.jpg"
# Nov 21 (RR-11): the portrait charts (fig5, fig8; portrait so phones can read them) filled a whole desktop screen
# inline. "float" puts them beside their paragraphs on desktop (fix_json moves each one up to just before its run of
# paragraphs so the text wraps beside it). Phones show floats full width. Empty set = back to plain inline.
FLOAT = {"fig8_band_signature.png", "fig5_emerging_hot_spots.png"}
# "swipe" = v4 opener (naip_swipe.py --opener 339-000641-35-1-2 --suffix _wide2022 --naip-year 2022): NAIP photo /
# Sentinel-2 spring
# NDVI, same wide 16:9 view (2,488 x 1,400 m). Nov 23 (RR-12, wide 2022 pair): the square Oct 2024 pair sat in the wide swipe frame with page-colour bands on both
# sides; the Oct 2024 flight is no longer served, so the wide view uses NAIP 2022-09-14. Square files kept unused.
SWIPE = [
    (
        F + "opener_naip_wide2022.jpg",
        "Aerial photo, September 2022: a straight cleared strip through pine forest north of Houston, the pipeline dashed and its 50 m strip outlined.",
    ),
    (
        F + "opener_ndvi_wide2022.jpg",
        "Satellite greenness, spring 2026, same view: the strip shows as a pale line through dark green forest.",
    ),
]


def sections():
    text = (HERE / "story_text.md").read_text(encoding="utf-8")
    parts = re.split(r"^## (\d+)\. (.+)$", text, flags=re.M)
    return {int(parts[k]): (parts[k + 1].strip(), parts[k + 2]) for k in range(1, len(parts), 3)}


def meta(body, key):
    """All values of '**Key...:** value' lines, in order."""
    return [m.group(1).strip() for m in re.finditer(rf"^\*\*{re.escape(key)}[^*]*:\*\*\s*(.+)$", body, flags=re.M)]


def paragraphs(body):
    paras = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(SKIP) or re.match(r"^\*\*Slide \d", s):
            continue
        s = re.sub(r"^\*\*(Text|Text above the map|Credits)[^*]*:\*\*\s*", "", s)
        if not s:
            continue
        s = re.sub(r"\s*\[(PENDING|nav)[^\]]*\]", "", s)
        s = re.sub(r"\[LANDON[^\]]*\]", "[names to confirm]", s)
        s = re.sub(r"^- ", "• ", s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        paras.append(s)
    return paras


AFTER = "**After the slides:**"  # in a sidecar section, text below this line goes after the sidecar


def slide_texts(n, body):
    """Paragraph lists, one per slide: split at '**Slide N...:**' lines, else one paragraph per slide."""
    body = body.partition(AFTER)[0]
    chunks = re.split(r"^\*\*Slide \d[^*]*:\*\*\s*$", body, flags=re.M)
    if len(chunks) > 1:
        return [paragraphs(c) for c in chunks[1:]]
    return [[p] for p in paragraphs(body)]


def slide_caps(body, n_media):
    """Caption per slide. '**Caption (slide N):**' lines go to slide N (Nov 23: with 2 captions for 3 slides the old
    rule dropped slide 2's caption, and deleting one line would have moved the other under the wrong chart).
    Without slide labels: one caption per slide when the counts match, else the last caption on the last slide."""
    caps = meta(body, "Caption")
    labelled = [
        (int(m.group(1)), m.group(2).strip())
        for m in re.finditer(r"^\*\*Caption \(slide (\d)\):\*\*\s*(.+)$", body, flags=re.M)
    ]
    if labelled:
        out = [""] * n_media
        for k, t in labelled:
            out[k - 1] = t
        return out
    if len(caps) == n_media:
        return caps
    return [""] * (n_media - 1) + [caps[-1] if caps else ""]


def clean_name(name):
    return re.sub(r"\s*\(.*?\)", "", re.sub(r"\s*\[[^\]]*\]", "", name)).strip()


def main(dry):
    sec = sections()
    cover = sec[1][1]
    title, subtitle = meta(cover, "Title")[0], meta(cover, "Subtitle")[0]
    plan = [(n, clean_name(sec[n][0]), sec[n][1]) for n in sorted(sec) if n >= 2]
    for n, name, b in plan:
        if n in SIDECARS:
            st = slide_texts(n, b)
            assert len(st) == len(SIDECARS[n]), (n, len(st), len(SIDECARS[n]))
            for f in SIDECARS[n]:
                assert (
                    f in ("map", "scene")
                    or (f == "swipe" and all((HERE / s).exists() for s, _ in SWIPE))
                    or (HERE / f).exists()
                ), f
    for f in LEGEND_PANEL.values():
        assert (HERE / f).exists(), f
    if dry:
        print("items: web map", WEBMAP, "| web scene", WEBSCENE, "| dashboard", DASHBOARD)
        print("cover:", title, "|", subtitle)
        print("switches: LEGEND_PANEL", LEGEND_PANEL, "| LEGEND_BUTTON", LEGEND_BUTTON, "| PANEL_SOURCE", PANEL_SOURCE)
        for n in (6, 9):
            print(" captions", n, [c[:45] for c in slide_caps(sec[n][1].partition(AFTER)[0], len(SIDECARS[n]))])
        for n, name, b in plan:
            if n in SIDECARS:
                after = b.partition(AFTER)[2]
                print(
                    n,
                    name,
                    "| inline" if INLINE and n not in KEEP_SIDECAR else "| sidecar",
                    [len(t) for t in slide_texts(n, b)],
                    SIDECARS[n],
                    f"| then {len(paragraphs(after))} paragraphs" if after else "",
                )
            else:
                print(
                    n,
                    name,
                    "|",
                    len(paragraphs(b)),
                    "paragraphs |",
                    IMAGES.get(n, []),
                    "| one-slide sidecar with the web map" if n == 5 and 5 in KEEP_SIDECAR else "",
                )
        return
    from arcgis.gis import GIS
    from arcgis.apps.storymap import Embed, Image, Map, Sidecar, StoryMap, Swipe, Text, TextStyles
    from arcgis.apps.storymap.story_content import SidecarSlide

    gis = GIS("pro")
    rec = HERE / "story_item.json"
    story = StoryMap(rec.exists() and json.loads(rec.read_text())["id"] or None, gis=gis)
    if rec.exists():
        # Timeline blocks have no working delete() in API 2.4.3, so old copies piled up: drop every top-level
        # block except cover, navigation and credits (fix_json prunes the orphaned nodes). Done on the raw JSON,
        # before content_list, because the API cannot parse a top-level web scene block (KeyError lightingDate).
        pp = story._properties
        root = pp["nodes"][pp["root"]]
        root["children"] = [
            c for c in root["children"] if pp["nodes"][c]["type"] in ("storycover", "navigation", "credits")
        ]
    cov = next((c for c in story.content_list if type(c).__name__ == "Cover"), None)
    # looked up now: after a top-level web scene is added, content_list raises KeyError 'lightingDate' (Nov 21)
    navn = next((c for c in story.content_list if type(c).__name__ == "Navigation"), None)
    if cov is not None:
        cov.title, cov.summary, cov.byline = title, subtitle, "Group 10, Texas A&M University"
    wm = gis.content.get(WEBMAP)

    # Captions and alt text set on a node before it is in the story are dropped by the API (2.4.3),
    # so they are recorded here, in document order, and written into the JSON by fix_json() below.
    media_meta = []

    def img(path, cap, alt):
        media_meta.append((Path(path).name, cap, alt))
        return Image(str(HERE / path))

    nav_heads = []
    for n, name, b in plan:
        b_slides, _, b_after = b.partition(AFTER)
        caps, alts = meta(b_slides, "Caption"), meta(b_slides, "Alt text")
        # the viewer's nav bar lists every h2, so only the 6 nav sections get h2; the rest are h3
        head = Text(name, TextStyles.HEADING if "[nav:" in sec[n][0] else TextStyles.SUBHEADING)
        story.add(head)
        if "[nav:" in sec[n][0]:
            nav_heads.append(head)
        if n == 5 and 5 in KEEP_SIDECAR:
            # VR-4 (Nov 23): the headline text scrolls in one docked slide beside the hexagon map; same layers,
            # caption and alt text as the inline map block below
            media_meta.append(("map", caps[0] if caps else "", alts[0] if alts else "", {"hexagons", "ecoregions"}))
            sc = Sidecar(style="docked-panel")
            story.add(sc)
            panel = [Text(p, TextStyles.PARAGRAPH) for p in paragraphs(b)]
            src = re.search(r"Source:.*$", caps[0]) if caps and PANEL_SOURCE else None
            if src:  # VR-17: the docked map's caption is not drawn, so its source sentence goes in the panel
                panel.append(Text(src.group(0), TextStyles.PARAGRAPH))
            if 5 in LEGEND_PANEL:  # VR-6: legend image under the text (fix_json matches it by file name)
                panel.append(img(LEGEND_PANEL[5], "", LEGEND_ALT))
            sc.slides = [SidecarSlide(content=panel, media=Map(wm))]
            continue
        if n in SIDECARS and INLINE and n not in KEEP_SIDECAR:
            # Nov 21 (RR-10, charts inline): each slide's text, then its media as its own block
            media_list = SIDECARS[n]
            for k, (texts, m) in enumerate(zip(slide_texts(n, b), media_list)):
                for p in texts:
                    story.add(Text(p, TextStyles.PARAGRAPH))
                alt = alts[k] if len(alts) == len(media_list) else ""
                if m == "scene":
                    media_meta.append(("map", "", alt))
                    story.add(Map(gis.content.get(WEBSCENE)))
                elif m == "map":
                    media_meta.append(("map", "", alt))
                    story.add(Map(wm))
                elif m == "swipe":
                    story.add(Swipe(content=[img(s, "", a) for s, a in SWIPE]))
                else:
                    cap = slide_caps(b_slides, len(media_list))[k]
                    story.add(img(m, cap, alt))
            if not b_after:
                continue
            b = b_after
            caps, alts = meta(b, "Caption"), meta(b, "Alt text")
        elif n in SIDECARS:
            sc = Sidecar(style="docked-panel")
            story.add(sc)
            slides = []
            media_list = SIDECARS[n]
            for k, (texts, m) in enumerate(zip(slide_texts(n, b), media_list)):
                if m == "scene":
                    media_meta.append(("map", "", alts[k] if len(alts) == len(media_list) else ""))
                    media = Map(gis.content.get(WEBSCENE))
                elif m == "map":
                    media_meta.append(("map", "", alts[k] if len(alts) == len(media_list) else ""))
                    media = Map(wm)
                elif m == "swipe":
                    media = Swipe(content=[img(s, "", a) for s, a in SWIPE])
                else:
                    alt = alts[k] if len(alts) == len(media_list) else ""
                    cap = slide_caps(b_slides, len(media_list))[k]
                    media = img(m, cap, alt)
                slides.append(SidecarSlide(content=[Text(p, TextStyles.PARAGRAPH) for p in texts], media=media))
            sc.slides = slides
            if not b_after:
                continue
            b = b_after  # e.g. section 9: SVI text, Try this, dashboard
            caps, alts = meta(b, "Caption"), meta(b, "Alt text")
        paras = paragraphs(b)
        steps = [p for p in paras if re.match(r"• <strong>.+?</strong>", p)]
        if n == 13 and steps:
            # the four steps as a waterfall Timeline block (Argon critique, Nov 18); heading = the bold word
            from arcgis.apps.storymap.story_content import Timeline, TimelineEvent

            i0 = paras.index(steps[0])
            for p in paras[:i0]:
                story.add(Text(p, TextStyles.PARAGRAPH))
            events = []
            for p in steps:
                m = re.match(r"• <strong>(.+?)</strong>\s*(.*)", p)
                body = m.group(2)[:1].upper() + m.group(2)[1:]
                events.append(
                    TimelineEvent(contents=[Text(m.group(1), TextStyles.SUBHEADING), Text(body, TextStyles.PARAGRAPH)])
                )
            story.add(Timeline(events=events, style="waterfall"))
            paras = paras[i0 + len(steps) :]
        for i, p in enumerate(paras):
            story.add(Text(p, TextStyles.PARAGRAPH))
            if n == 11 and i == 0:
                # all 172 spill events by test group, spills layer only (Argon critique item 7, AR7)
                mc, ma = meta(b, "Map caption"), meta(b, "Map alt text")
                media_meta.append(
                    ("map", mc[0] if mc else "", ma[0] if ma else "", {"ecoregions", "spills"})
                )  # MZ1 Nov 22: ecoregion outlines frame Texas around the dots
                story.add(Map(wm), caption=mc[0] if mc else "")
        if n == 5:
            # explicit layers (AG-11, Nov 21): the web map now opens on counties for the dashboard; this block keeps
            # the hexagons, ecoregion outlines and spills it showed before
            media_meta.append(
                ("map", caps[0] if caps else "", alts[0] if alts else "", {"hexagons", "ecoregions"})
            )  # MZ1 Nov 22: spill dots hid the hexagons (they have their own map in section 9)
            story.add(Map(wm), caption=caps[0] if caps else "")
        elif n == 9:
            media_meta.append(("embed", "", alts[0] if alts else ""))
            try:
                story.add(Embed(DASHBOARD, display="inline"))
            except Exception as e:
                print("dashboard embed failed, added a link instead:", e)
                story.add(Text(f'<a href="{DASHBOARD}">Open the dashboard</a>', TextStyles.PARAGRAPH))
        for k, f in enumerate(IMAGES.get(n, [])):
            story.add(img(f, caps[k] if k < len(caps) else "", alts[k] if k < len(alts) else ""))
    if navn is not None:
        navn.links = nav_heads
    if cov is not None:
        cov.type = "sidebyside"
        # v4 no longer uses the hexagon map in a block, so the cover gets it directly (else fix_json found no cover image)
        cov.media = Image(str(HERE / F / COVER))
    theme_id = ensure_theme(gis, rec)
    fix_json(story._properties, media_meta, meta(cover, "Alt text")[0], theme_id)
    item = story.save(
        title="The Green Gap (2026 StoryMaps Competition, draft)",
        tags=["pipelines", "Texas", "Sentinel-2", "Landsat", "lidar", "emerging hot spot"],
        access="private",
        publish=False,
    )
    set_thumbnail(item)  # gallery and link-card picture (RB5/DB2): the item had none
    try:
        item.move("GEOG 392 Group 10")
    except Exception as e:
        print("move to folder failed:", e)
    rec.write_text(
        json.dumps(
            {"id": item.id, "url": f"https://storymaps.arcgis.com/stories/{item.id}/edit", "theme": theme_id}, indent=2
        )
    )
    # drop item resource files no longer used by the story (storage, AG2)
    used = {Path(str(r.get("data", {}).get("resourceId", ""))).name for r in story._properties["resources"].values()}
    for r in item.resources.list():
        name = r["resource"]
        # the API keeps an existing resource of the same name, so a redrawn image must be replaced by hand
        local = next(
            (
                p
                for p in (
                    HERE / "figures" / name,
                    HERE / "lidar" / name,
                    HERE / "lidar" / "figures" / name,
                    HERE / "lidar" / "scene" / name,
                )
                if p.exists()
            ),
            None,
        )
        if name in used and local is not None and local.stat().st_size != r["size"]:
            item.resources.update(file=str(local), file_name=name)
            print("replaced changed resource", name, r["size"], "->", local.stat().st_size)
        if not name.startswith("draft") and name not in used:
            item.resources.remove(file=name)
            print("removed unused resource", name, r["size"])
    item = gis.content.get(item.id)
    print("saved", item.id, item.access, item.title, "size MB", round(item.size / 1e6, 2))


# Custom theme from the design spec (STORYMAP_2025_WINNERS_LESSONS.md, "Design spec", item 1 and 3). Schema copied
# from a 2025 winner's public "StoryMap Theme" item. Private item, a few KB, folder "GEOG 392 Group 10".
THEME = {
    "title": "The Green Gap theme",
    "baseThemeId": "summit",
    "isFromOrgTheme": False,
    "variables": {
        "headerFooterBackgroundColor": "#500000",
        "backgroundColor": "#faf9f6",
        "titleFontId": "avenirNext",
        "titleColor": "#1c1917",
        "bodyFontId": "notoSerif",
        "bodyColor": "#1c1917",
        "bodyMutedColor": "#6b6461",
        "themeColor1": "#1c1917",
        "themeColor2": "#b2182b",
        "themeColor3": "#2166ac",
        "basemapPrimary": "lightGrayCanvas",
        "basemapAlt": "humanGeographyLight",
        "basemapImagery": "worldImagery",
        "titleColorDark": "#1c1917",
        "bodyColorDark": "#1c1917",
        "titleColorLight": "#ffffff",
        "bodyColorLight": "#ffffff",
        "blockQuoteStyle": "line-left",
        "separatorStyle": "line-single",
        "buttonShape": "softened",
    },
    "resources": {},
}


def ensure_theme(gis, rec):
    old = json.loads(rec.read_text()).get("theme") if rec.exists() else None
    it = gis.content.get(old) if old else None
    if it is None:
        it = gis.content.add(
            {
                "type": "StoryMap Theme",
                "title": THEME["title"],
                "typeKeywords": "arcgis-storymaps,StoryMap,StoryMap Theme",
                "text": json.dumps(THEME),
            }
        )
        try:
            it.move("GEOG 392 Group 10")
        except Exception as e:
            print("theme move failed:", e)
    else:
        it.update(data=json.dumps(THEME))
    print("theme", it.id, it.access)
    return it.id


def fix_json(p, media_meta, cover_alt, theme_id=None):
    """Write captions/alt text in document order, embed the dashboard inline, give the cover the hexagon map,
    link the custom theme, and prune nodes and resources left unreachable by earlier builds."""
    nodes, root = p["nodes"], p["root"]
    if theme_id:
        rdata = nodes[root].setdefault("data", {})
        rid = rdata.get("storyTheme") or "r-greengaptheme"
        rdata["storyTheme"] = rid
        p["resources"][rid] = {
            "type": "story-theme",
            "data": {"themeId": "summit", "themeBaseVariableOverrides": {}, "themeItemId": theme_id},
        }

    def refs(obj, out):
        if isinstance(obj, str) and obj.startswith(("n-", "r-")):
            out.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                refs(v, out)
        elif isinstance(obj, list):
            for v in obj:
                refs(v, out)
        return out

    cover_rid = None
    for (
        k,
        nd,
    ) in nodes.items():  # drop the cover image node; it is re-added below (keep its resource if it is the hexagon map)
        if nd["type"] == "storycover":
            for c in nd.get("children", []):
                cn = nodes.get(c, {})
                r = p["resources"].get(cn.get("data", {}).get("image"), {})
                if (
                    cn.get("type") == "image"
                    and Path(str(r.get("data", {}).get("resourceId") or r.get("data", {}).get("src", ""))).name == COVER
                ):
                    cover_rid = cn["data"]["image"]
            nd["children"] = []
    order, seen = [], set()

    def walk(nid):
        if nid in seen or nid not in nodes:
            return
        seen.add(nid)
        order.append(nid)
        for r in refs(nodes[nid].get("children", []), []) + refs(nodes[nid].get("data", {}), []):
            if r.startswith("n-"):
                walk(r)

    walk(root)

    def fname(node):
        r = p["resources"].get(node["data"].get("image") or node["data"].get("map"), {})
        return Path(str(r.get("data", {}).get("resourceId") or r.get("data", {}).get("src", ""))).name

    pending = list(media_meta)
    for nid in order:
        nd = nodes[nid]
        kind = {"image": None, "webmap": "map", "embed": "embed"}.get(nd["type"], "skip")
        if kind == "skip":
            continue
        key = fname(nd) if nd["type"] == "image" else kind
        hit = next((k for k, m in enumerate(pending) if m[0] == key), None)
        if hit is None:
            print("WARNING no caption/alt recorded for", nd["type"], key)
            continue
        m = pending.pop(hit)
        cap, alt = m[1], m[2]
        nd["data"]["alt"] = alt
        if nd["type"] == "webmap" and len(m) > 3:  # per-block layer visibility (the maps share one resource)
            base = p["resources"][nd["data"]["map"]]["data"]["mapLayers"]
            nd["data"]["mapLayers"] = [dict(l, visible=l["id"] in m[3]) for l in base]
            if LEGEND_BUTTON:  # VR-6: the web map's own legend, behind a button (not pinned)
                nd["data"]["isShowingLegend"] = True
                nd["data"]["legendPinned"] = False
        is_scene = p["resources"].get(nd["data"].get("map"), {}).get("data", {}).get("itemType") == "Web Scene"
        if nd["type"] == "webmap" and not is_scene:  # without an extent the viewer opened zoomed into one hexagon
            nd["data"]["extent"] = dict(TEXAS)
            nd["data"]["viewPlacement"] = "extent"  # fit the frame on any screen (as the winners do)
            pt = {"x": TX_C[0], "y": TX_C[1], "spatialReference": {"wkid": 102100, "latestWkid": 3857}}
            nd["data"]["center"] = pt
            nd["data"]["zoom"] = 6
            nd["data"]["viewpoint"] = {"rotation": 0, "scale": 9244648.868618, "targetGeometry": dict(pt)}
        if nd["type"] != "embed":
            nd["data"]["caption"] = cap
        else:
            nd["data"]["display"] = "inline"
            nd.setdefault("config", {})["size"] = "wide"  # standard size cut off the dashboard's left panel
            # phones show embeds as a link card; without these it read "tamu.maps.arcgis.com / No description"
            nd["data"]["title"] = "Pipelines from Space: explore the gap (dashboard)"
            nd["data"]["description"] = "Find your county on the map of the greenness gap beside Texas pipelines."
        if key == COVER:
            cover_rid = nd["data"]["image"]
    if pending:
        print("WARNING unused caption/alt entries:", [m[0] for m in pending])
    # docked-panel sidecars default to "fill", which cropped the charts' labels and edges (render check Nov 20);
    # "fit" shows the whole figure on the page colour (schema from two 2025 winners' public JSON)
    for k in order:
        if nodes[k]["type"] in ("immersive-slide", "swipe"):
            kids = nodes[k].get("children", []) + refs(nodes[k].get("data", {}), [])
            for c in kids:
                if nodes.get(c, {}).get("type") == "image":
                    nodes[c].setdefault("config", {})["placement"] = {
                        "type": "fit",
                        "fill": {"x": 0.5, "y": 0.5},
                        "fit": {"color": "backgroundColor"},
                    }
    for k in order:  # inline image widths (SIZES); images inside swipes keep theirs
        if nodes[k]["type"] == "image" and fname(nodes[k]) in SIZES:
            nodes[k].setdefault("config", {})["size"] = SIZES[fname(nodes[k])]
    rk = nodes[root]["children"]
    for k in list(rk):  # floated charts: float beside the paragraphs that come before them
        if nodes[k]["type"] == "image" and fname(nodes[k]) in FLOAT:
            nodes[k].setdefault("config", {}).update({"size": "float", "floatAlignment": "end"})
            i = j = rk.index(k)
            while j > 0 and nodes[rk[j - 1]]["type"] == "text" and nodes[rk[j - 1]]["data"].get("type") == "paragraph":
                j -= 1
            rk.insert(j, rk.pop(i))
            # a heading or paragraph does not clear a float, so the next section opened beside the chart (render
            # check Nov 21); a separator after the section's paragraphs ends the float (inline images already do)
            e = j + 1
            while e < len(rk) and nodes[rk[e]]["type"] == "text" and nodes[rk[e]]["data"].get("type") == "paragraph":
                e += 1
            if e < len(rk) and nodes[rk[e]]["type"] != "image":
                sid = "n-clear-" + Path(fname(nodes[k])).stem[:12]
                nodes[sid] = {"type": "separator"}
                rk.insert(e, sid)
                order.append(sid)
            print(
                "float",
                fname(nodes[k]),
                "moved up",
                i - j,
                "paragraphs; separator",
                e < len(rk) and rk[e].startswith("n-clear"),
            )
    for k in order:  # the API saves the navigation hidden; show the 6 nav labels
        if nodes[k]["type"] == "navigation":
            nodes[k].setdefault("config", {})["isHidden"] = False
    cov = next(k for k in order if nodes[k]["type"] == "storycover")
    if cover_rid:
        nodes["n-cover1"] = {"type": "image", "data": {"image": cover_rid, "caption": "", "alt": cover_alt}}
        nodes[cov]["children"] = ["n-cover1"]
        nodes[cov]["data"]["type"] = "sidebyside"
        order.append("n-cover1")
    keep = set(order)
    for k in [k for k in nodes if k not in keep]:
        del nodes[k]
    used_r = {r for k in keep for r in refs(nodes[k].get("data", {}), []) if r.startswith("r-")}
    for k in [k for k in p["resources"] if k not in used_r]:
        del p["resources"][k]
    print("fix_json: nodes", len(nodes), "resources", len(p["resources"]))


def set_thumbnail(item):
    """3:2 centre crop of the cover, 600 x 400, as the item thumbnail."""
    from PIL import Image as PImage

    im = PImage.open(HERE / F / COVER).convert("RGB")
    w, h = im.size
    cw, ch = (w, round(w * 2 / 3)) if w * 2 / 3 <= h else (round(h * 3 / 2), h)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    out = HERE / F / "thumb_story.jpg"
    im.crop((x0, y0, x0 + cw, y0 + ch)).resize((600, 400), PImage.LANCZOS).save(out, quality=88)
    print("thumbnail:", item.update(thumbnail=str(out)))


if __name__ == "__main__":
    main("--dry-run" in sys.argv)
