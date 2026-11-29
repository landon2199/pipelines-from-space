"""Build the three outside inputs of the people analysis (analysis/people/) from public downloads.

Subcommands (one script, three inputs):
  parcels  Texas land parcel outlines  -> <out>/parcels_TX.gpkg, layer `parcels` (prop_id, acres, county)
  values   parcel values by (county, prop_id) -> <out>/parcel_values.sqlite, table `parcel` (county, prop_id, land, mkt,
           imp, acres)
  flood    FEMA flood zones for Texas  -> <out>/flood_TX.gpkg, layer `flood` (cls, zone, subty, bfe, dfirm, oid)
Each one downloads what it needs into --raw (skipping files already there, resuming a cut-off download) and then builds
its output. Point the analysis at the results with GEOG392_PARCELS, GEOG392_PARCEL_VALUES and GEOG392_FLOOD (or leave the
outputs where the defaults look for them).

Sources
  Parcels and values: TxGIO (Texas Geographic Information Office) StratMap Land Parcels 2026, the statewide file
  stratmap26-landparcels_48_lp.zip (2,714,287,962 bytes, one file geodatabase of 14,279,876 outlines in Web Mercator;
  the server dates it 2026-10-06) from the TxGIO DataHub (https://data.geographic.texas.gov/, collection
  "stratmap-2026-land-parcels", acquired 2026-09-25, published 2026-10-01). The file's address comes from the DataHub's
  own API (https://api.tnris.org/api/v1/). Licence: Creative Commons Zero v1.0 (CC0-1.0), as the DataHub states for the
  collection. The values are the county appraisal districts' own, passed on by TxGIO as delivered. The DataHub also has
  253 county zips (6.2 GB, dated 2026-09-30). They are not used: they hold the same outlines but an older state of the
  attributes (for example no market values for Bexar County, which the statewide file has).
  Flood: FEMA National Flood Hazard Layer (NFHL), layer 28 "Flood Hazard Zones" (S_FLD_HAZ_AR) of FEMA's public NFHL
  map service, https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28, Texas polygons (DFIRM_ID starting
  with 48). The service is live: FEMA changes it as flood maps are revised, and the build records the service's
  "Published" stamp and the polygon counts in <out>/flood_TX.sources.json. FEMA publishes NFHL as a U.S. Government work
  with no use restriction; cite FEMA and the date accessed. (FEMA's Map Service Center also serves a dated state zip,
  NFHL_48_<date>.zip, but only through its search form, so this script uses the map service.)

What is kept
  parcels: PROP_ID as published (text, for example "11422.0000"), COUNTY (upper case), acres = polygon area in EPSG:6579
  (NAD83(2011) Texas Centric Albers, equal area) / 4046.8564224 rounded to 0.01, and the outline in EPSG:4326 (invalid
  outlines repaired with shapely.make_valid; empty ones dropped and counted). Nothing else.
  values: county, prop_id, land (LAND_VALUE), mkt (MKT_VALUE), imp (IMP_VALUE) as whole dollars, where 0 or a missing
  value is stored as NULL, and acres = the appraisal district's legal acreage (LEGAL_AREA when its unit is acres, or
  square feet / 43,560). Owner, mailing, situs and legal-description fields are never read into memory: only the columns
  named in VALUE_COLUMNS are selected.
  flood: cls (fw = floodway, sfha = 1% annual chance zones A/AE/AH/AO/AR/A99/V/VE, levee = area with reduced risk due to
  a levee, x500 = other shaded zone X (0.2% and other 1% subtypes), min = minimal hazard, other = open water, area not
  included and the rest), zone (FLD_ZONE), subty (ZONE_SUBTY), bfe (STATIC_BFE, empty when none), dfirm (DFIRM_ID), oid
  (the service's OBJECTID, which changes between releases) and the outline. The outline keeps FEMA's own NAD83
  longitude/latitude values and is labelled EPSG:4326, as the other inputs are, so that the point-in-polygon joins of
  the people scripts compare like with like. (Asking the service for true WGS 84 would shift every outline by about a
  metre against the segment points, whose own EPSG:6579 to 4326 step does not shift them.) Coordinates are requested
  rounded to 7 decimals of a degree (about 1 cm, PRECISION): the service refuses a few very large outlines otherwise.

Usage (from the repository root; --raw defaults to <project>/raw/people, --out to <project>/data/parcels or /flood)
  python prep/people_inputs.py parcels --raw R --out O/parcels
  python prep/people_inputs.py values  --raw R --out O/parcels
  python prep/people_inputs.py flood   --raw R --out O/flood
  Options: --counties 48201,48329 (FIPS, 3 or 5 digits, or county names) builds a subset (parcels and values need the
  county list; flood takes the same FIPS); --download-only; --no-download (use only files already in --raw).

Disk and time (statewide; measured on Nov 27, 2026 on a Windows PC with 64 GB RAM and a fast connection)
  parcels: download 2.7 GB (a few minutes), unzip 6.3 GB (temporary, deleted after the build), build 7 minutes, output
           5.7 GB.
  values:  the same download (reused), unzip again, 3.5 minutes, output 0.83 GB.
  flood:   download 8.1 GB of GeoJSON lines in about 80 minutes (FEMA's service is slow on the largest outlines; one
           request per page, with a pause), build 7 minutes, output 4.2 GB.
  Disk at most about 28 GB in all (10.8 GB raw, 6.3 GB unzipped while building, 10.8 GB outputs). Memory about 3 GB at
  most: rows are read and written CHUNK at a time (parcels and values use feature ids, which are fast at any depth).
  Safe to stop and start again: finished downloads are kept, a cut-off one resumes, and an output is written to a
  .part file and renamed only when complete.

Checked against the copies used for the Nov 20 results (Nov 27, 2026)
  values:  all 14,279,876 rows, every county: land, market and improvement values and ids identical to the copy used.
  parcels: 14,279,876 outlines (the copy used has 14,279,874); prop_id lists identical in 251 of 253 counties; 99.9% of
           outlines identical to 1 cm in 250 random windows, the rest repaired differently.
  flood:   236,879 polygons (the copy used has 212,886): FEMA's service holds newer or differently cut polygons. Class
           at the 296,191 measured segment midpoints agrees for 99.5% (the changes are mostly minimal-hazard X and 1%
           zones swapping).
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import shutil
import sqlite3
import sys
import time
import warnings
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyogrio  # noqa: E402
import requests  # noqa: E402
import shapely  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # GDAL: polygons with very many parts (slow, not wrong)

# The script says what it is. TxGIO's download network may turn it away (HTTP 403, seen on Nov 27, 2026); the script then
# stops and says how to download the statewide file in a browser instead (see MANUAL_DOWNLOAD).
UA = "geog392-people-inputs/1.0 (research download script)"
MANUAL_DOWNLOAD = (
    "TxGIO's server refused the download (HTTP 403). Download the file in a web browser instead:\n  {url}\n"
    "save it as {dest}\nand run this command again with --no-download."
)
HEADERS = {"User-Agent": UA}
TNRIS_API = "https://api.tnris.org/api/v1"
PARCEL_COLLECTION = "stratmap-2026-land-parcels"  # the DataHub's key for the 2026 release
STATE_ZIP = "stratmap26-landparcels_48_lp.zip"  # the statewide file: one geodatabase, Web Mercator, about 2.7 GB
FEMA_LAYER = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28"
FEMA_SERVICE = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer"
EQUAL_AREA = 6579
M2_PER_ACRE = 4046.8564224
CHUNK = 200_000  # rows read, repaired and written at a time
PAUSE = 0.3  # seconds between requests, to be gentle with the servers
PAGE = 500  # FEMA polygons per request (the service allows 2,000)
PRECISION = 7  # decimals of a degree (about 1 cm) in the coordinates the service sends; the largest outlines need it
SFHA_ZONES = ("A", "AE", "AH", "AO", "AR", "A99", "V", "VE")
# The only parcel columns ever selected from the geodatabase (case-insensitive match). Owner and mailing fields are not
# in this list and are never read.
PARCEL_COLUMNS = ["PROP_ID", "COUNTY"]
VALUE_COLUMNS = ["PROP_ID", "COUNTY", "LAND_VALUE", "IMP_VALUE", "MKT_VALUE", "LEGAL_AREA", "LGL_AREA_UNIT"]
FEMA_FIELDS = "OBJECTID,DFIRM_ID,FLD_ZONE,ZONE_SUBTY,STATIC_BFE"


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def retry(fn, tries: int = 5, what: str = "request"):
    """Call fn(); on a network or server error wait and try again (waits 5, 10, 20 ... seconds)."""
    for k in range(tries):
        try:
            return fn()
        except (requests.RequestException, OSError, ValueError) as e:
            if k == tries - 1:
                raise
            wait = 5 * 2**k
            log(f"  {what} failed ({type(e).__name__}: {str(e)[:100]}); retry in {wait} s")
            time.sleep(wait)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(s: requests.Session, url: str, dest: Path) -> int:
    """Download url to dest, streaming to disk and resuming a cut-off <dest>.part. Returns the size in bytes.
    A finished file is kept as is; a size that disagrees with the server's total is an error."""
    if dest.exists():
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    def once() -> int:
        have = part.stat().st_size if part.exists() else 0
        with s.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=(30, 120)) as r:
            if r.status_code == 416:  # nothing left to send: the part is the whole file
                return part.stat().st_size
            if r.status_code == 403:  # turned away: no use retrying (SystemExit is not caught by retry)
                sys.exit(MANUAL_DOWNLOAD.format(url=url, dest=dest))
            r.raise_for_status()
            if r.status_code == 206:
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
            else:  # the server ignored the range: start over
                have, total = 0, int(r.headers.get("Content-Length", 0)) or None
            with open(part, "ab" if have else "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
        size = part.stat().st_size
        if total and size != total:
            raise OSError(f"got {size} of {total} bytes")
        return size

    size = retry(once, what=dest.name)
    part.replace(dest)
    return size


def fips_list(text: str | None) -> list[str] | None:
    """'48201,329,Midland' -> ['48201', '48329', 'MIDLAND'] (names are kept for matching county names)."""
    if not text:
        return None
    out = []
    for t in (x.strip() for x in text.split(",") if x.strip()):
        out.append(("48" + t.zfill(3) if len(t) <= 3 else t) if t.isdigit() else t.upper())
    return out


# ---- TxGIO parcels and values ----------------------------------------------------------------------------------------
def txgio_statewide_file(s: requests.Session) -> tuple[dict, dict]:
    """The 2026 collection's record and its statewide zip {url, api_bytes}, from the DataHub API."""
    r = retry(lambda: s.get(f"{TNRIS_API}/collections", params={"search": "land parcels"}, timeout=60), what="API")
    r.raise_for_status()
    coll = next(c for c in r.json()["results"] if c["s_three_key"] == PARCEL_COLLECTION)
    url, params = f"{TNRIS_API}/resources", {"collection_id": coll["collection_id"], "limit": 300}
    while url:
        r = retry(lambda: s.get(url, params=params, timeout=60), what="API")
        r.raise_for_status()
        page = r.json()
        for it in page["results"]:
            if it["area_type"] == "state":
                return coll, {"url": it["resource"], "api_bytes": it["filesize"]}
        url, params = page["next"], None
    sys.exit("The DataHub lists no statewide file for this collection")


def download_parcels(raw: Path, download: bool = True) -> tuple[dict | None, dict]:
    """Fetch the statewide zip into raw/ and write raw/manifest_parcels.csv (file, bytes, sha256, url, server dates).
    Returns (collection record or None, the file's manifest row)."""
    raw.mkdir(parents=True, exist_ok=True)
    s = session()
    coll, info = txgio_statewide_file(s) if download else (None, None)
    dest = raw / STATE_ZIP
    if download and not dest.exists():
        t0 = time.time()
        log(f"downloading {info['url']} (about 2.7 GB)")
        fetch(s, info["url"], dest)
        log(f"  done in {time.time() - t0:.0f} s")
    if not dest.exists():
        sys.exit(f"{dest.name} is not in {raw} (run without --no-download)")
    row = {"file": dest.name, "bytes": dest.stat().st_size, "url": info["url"] if info else ""}
    if download:  # what the server says about the file now (a silent re-upload would show here)
        head = retry(lambda: s.get(info["url"], headers={"Range": "bytes=0-0"}, timeout=60), what="HEAD")
        if head.ok:
            row["last_modified"], row["etag"] = head.headers.get("Last-Modified", ""), head.headers.get("ETag", "")
    old = {}
    if (raw / "manifest_parcels.csv").exists():
        with open(raw / "manifest_parcels.csv", newline="", encoding="utf-8") as fh:
            old = next(csv.DictReader(fh), {})
    same = old.get("file") == row["file"] and old.get("bytes") == str(row["bytes"])
    if same and not download:  # keep what the server said when the file was downloaded
        row.update({k: old.get(k, "") for k in ("url", "last_modified", "etag")})
    row["sha256"] = old["sha256"] if same and old.get("sha256") else sha256(dest)  # hashed once per file
    with open(raw / "manifest_parcels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "bytes", "sha256", "url", "last_modified", "etag"])
        w.writeheader()
        w.writerow({k: row.get(k, "") for k in w.fieldnames})
    return coll, row


def open_gdb(raw: Path):
    """Unzip the statewide file geodatabase into raw/_unzipped (about 6.3 GB, removed after the build) and return
    (gdb path, {UPPER name: real name} of its fields). Field names only; no values are read."""
    work = raw / "_unzipped"
    if not list(work.glob("*.gdb")):
        tmp = raw / "_unzipped.part"  # renamed when complete, so a cut-off unzip is never mistaken for a finished one
        shutil.rmtree(tmp, ignore_errors=True)
        log("unzipping the file geodatabase (about 6.3 GB)")
        with zipfile.ZipFile(raw / STATE_ZIP) as z:
            z.extractall(tmp)
        tmp.rename(work)
    gdb = next(work.glob("*.gdb"))
    return gdb, {n.upper(): n for n in pyogrio.read_info(gdb)["fields"]}


def select_fids(gdb: Path, names: dict, only: list[str] | None) -> np.ndarray:
    """Feature ids (row keys) of the rows to build, in file order: all of them, or those whose FIPS or COUNTY is in
    `only`. (Reading by id is direct; skipping n rows with skip_features gets slower the deeper the offset.)"""
    c = pyogrio.read_dataframe(gdb, columns=[names["FIPS"], names["COUNTY"]], read_geometry=False, fid_as_index=True)
    if only:
        hit = c[names["FIPS"]].isin(only) | c[names["COUNTY"]].str.upper().isin(only)
        if not hit.any():
            sys.exit(f"No county matches {only}")
        c = c[hit.to_numpy()]
    return c.index.to_numpy()


def chunks(gdb: Path, fids: np.ndarray, columns: list[str], geometry: bool):
    """Yield the selected rows CHUNK at a time as a DataFrame / GeoDataFrame."""
    for start in range(0, len(fids), CHUNK):
        yield pyogrio.read_dataframe(
            gdb, columns=columns, read_geometry=geometry, fids=fids[start : start + CHUNK].tolist()
        )


def polygons_only(g):
    """A repaired outline as Polygon/MultiPolygon: drop the points and lines make_valid can leave behind."""
    if g is None or g.is_empty:
        return None
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = []
    stack = list(shapely.get_parts(g))
    while stack:
        p = stack.pop()
        if p.geom_type == "Polygon" and not p.is_empty:
            parts.append(p)
        elif p.geom_type in ("MultiPolygon", "GeometryCollection"):
            stack += list(shapely.get_parts(p))
    return shapely.multipolygons(parts) if parts else None


def repair(geoms: np.ndarray) -> tuple[np.ndarray, int]:
    """Outlines with the invalid ones repaired; returns (outlines, number repaired)."""
    geoms = geoms.copy()
    bad = ~shapely.is_valid(geoms) & ~shapely.is_missing(geoms)
    if bad.any():
        geoms[bad] = [polygons_only(g) for g in shapely.make_valid(geoms[bad])]
    return geoms, int(bad.sum())


def build_parcels(raw: Path, out: Path, only: list[str] | None) -> dict:
    """Write out/parcels_TX.gpkg (layer parcels) from the statewide geodatabase, CHUNK rows at a time."""
    import geopandas as gpd

    out.mkdir(parents=True, exist_ok=True)
    final, part = out / "parcels_TX.gpkg", out / "parcels_TX.gpkg.part"
    part.unlink(missing_ok=True)
    gdb, names = open_gdb(raw)
    fids = select_fids(gdb, names, only)
    cols = [names["PROP_ID"], names["COUNTY"]]
    stats = {"rows": 0, "repaired": 0, "dropped_empty": 0}
    first, t0 = True, time.time()
    for i, ch in enumerate(chunks(gdb, fids, cols, True), 1):
        ch = ch.to_crs(4326)  # the statewide file is in Web Mercator
        geom, fixed = repair(ch.geometry.values)
        stats["repaired"] += fixed
        keep = ~shapely.is_missing(geom)
        stats["dropped_empty"] += int((~keep).sum())
        g = gpd.GeoDataFrame(
            {"prop_id": ch[names["PROP_ID"]].astype("object"), "county": ch[names["COUNTY"]].str.strip().str.upper()},
            geometry=geom,
            crs=4326,
        )[keep]
        area = g.geometry.to_crs(EQUAL_AREA).area.to_numpy() / M2_PER_ACRE
        g.insert(1, "acres", np.round(area, 2))
        pyogrio.write_dataframe(
            g,
            part,
            layer="parcels",
            driver="GPKG",
            geometry_type="MultiPolygon",
            promote_to_multi=True,
            append=not first,
        )
        first = False
        stats["rows"] += len(g)
        if i % 5 == 0:
            log(f"  parcels: {stats['rows']:,} outlines written, {time.time() - t0:.0f} s")
    part.replace(final)
    log(f"wrote {final} ({final.stat().st_size / 1e9:.2f} GB), {stats['rows']:,} outlines")
    return stats


def clean_money(v: pd.Series) -> pd.Series:
    """Whole dollars, with 0, negative and missing values as NA (the analysis only uses values above 0)."""
    v = pd.to_numeric(v, errors="coerce")
    return v.where(v > 0).round().astype("Int64")


def legal_acres(area: pd.Series, unit: pd.Series) -> pd.Series:
    """The appraisal district's acreage in acres; square feet are converted, other or missing units are NA."""
    a = pd.to_numeric(area, errors="coerce")
    u = unit.fillna("").str.lower().str.replace(r"[^a-z]", "", regex=True)
    out = pd.Series(np.nan, index=a.index)
    out[u.isin(["acres", "acre", "ac"])] = a
    sq = u.isin(["sqft", "squarefeet", "squarefoot", "sf"])
    out[sq] = a[sq] / 43560.0
    return out.where(out > 0).round(3)


def build_values(raw: Path, out: Path, only: list[str] | None) -> dict:
    """Write out/parcel_values.sqlite (table parcel) from the statewide geodatabase. Only VALUE_COLUMNS are read."""
    out.mkdir(parents=True, exist_ok=True)
    final, part = out / "parcel_values.sqlite", out / "parcel_values.sqlite.part"
    part.unlink(missing_ok=True)
    gdb, names = open_gdb(raw)
    fids = select_fids(gdb, names, only)
    cols = [names[c] for c in VALUE_COLUMNS]
    con = sqlite3.connect(part)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute(
        "CREATE TABLE parcel(county TEXT NOT NULL, prop_id TEXT, land INTEGER, mkt INTEGER, imp INTEGER, acres REAL)"
    )
    stats, t0 = {"rows": 0}, time.time()
    for i, ch in enumerate(chunks(gdb, fids, cols, False), 1):
        ch = ch.rename(columns={v: k for k, v in names.items() if k in VALUE_COLUMNS})
        d = pd.DataFrame(
            {
                "county": ch["COUNTY"].str.strip().str.upper(),
                "prop_id": ch["PROP_ID"].astype("object"),
                "land": clean_money(ch["LAND_VALUE"]),
                "mkt": clean_money(ch["MKT_VALUE"]),
                "imp": clean_money(ch["IMP_VALUE"]),
                "acres": legal_acres(ch["LEGAL_AREA"], ch["LGL_AREA_UNIT"]),
            }
        ).astype(object)
        d = d.where(d.notna(), None)
        con.executemany("INSERT INTO parcel VALUES (?,?,?,?,?,?)", d.itertuples(index=False, name=None))
        con.commit()
        stats["rows"] += len(d)
        if i % 10 == 0:
            log(f"  values: {stats['rows']:,} rows, {time.time() - t0:.0f} s")
    con.execute("CREATE INDEX parcel_key ON parcel(county, prop_id)")
    con.commit()
    con.close()
    part.replace(final)
    log(f"wrote {final} ({final.stat().st_size / 1e9:.2f} GB), {stats['rows']:,} rows")
    return stats


def write_sources(path: Path, info: dict) -> None:
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    log(f"wrote {path}")


def cmd_parcels_or_values(a, which: str) -> None:
    only = fips_list(a.counties)
    raw = Path(a.raw)
    coll, row = download_parcels(raw, download=not a.no_download)
    if a.download_only:
        return
    t0 = time.time()
    stats = (build_parcels if which == "parcels" else build_values)(raw, Path(a.out), only)
    if not a.keep_unzipped:
        shutil.rmtree(raw / "_unzipped", ignore_errors=True)
    write_sources(
        Path(a.out) / ("parcels_TX.sources.json" if which == "parcels" else "parcel_values.sources.json"),
        {
            "built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source": "TxGIO StratMap Land Parcels 2026, statewide file (DataHub collection stratmap-2026-land-parcels)",
            "licence": "Creative Commons Zero v1.0 Universal (CC0-1.0)",
            "acquired": coll and coll["acquisition_date"],
            "published": coll and coll["publication_date"],
            "file": row,
            "counties_requested": only or "all",
            "seconds": round(time.time() - t0),
            **stats,
        },
    )


# ---- FEMA flood zones ------------------------------------------------------------------------------------------------
def fema_query(s: requests.Session, **params) -> dict:
    """POST a query to the NFHL layer and return its JSON; a service error is an error here too."""

    def once():
        r = s.post(f"{FEMA_LAYER}/query", data={"f": "json", **params}, timeout=180)
        r.raise_for_status()
        j = r.json()
        if "error" in j:
            raise ValueError(f"FEMA service: {j['error']}")
        return j

    return retry(once, what="FEMA query")


def fema_dfirms(s: requests.Session, only: list[str] | None) -> dict[str, int]:
    """{DFIRM_ID: polygon count} for Texas (DFIRM_ID starting 48), from one grouped-count query."""
    stat = json.dumps([{"statisticType": "count", "onStatisticField": "OBJECTID", "outStatisticFieldName": "n"}])
    j = fema_query(s, where="DFIRM_ID LIKE '48%'", outStatistics=stat, groupByFieldsForStatistics="DFIRM_ID")
    out = {f["attributes"]["DFIRM_ID"]: int(f["attributes"]["n"]) for f in j["features"]}
    if only:
        out = {k: v for k, v in out.items() if any(k.startswith(o) for o in only if o.isdigit())}
        if not out:
            sys.exit(f"No flood map matches {only}")
    return dict(sorted(out.items()))


def download_dfirm(s: requests.Session, dfirm: str, expected: int, dest: Path) -> int:
    """All polygons of one DFIRM as GeoJSON lines (one feature per line, NAD83 values), paged by OBJECTID. A cut-off
    <dest>.part is continued after its last OBJECTID; a page that fails is retried with fewer polygons."""
    if dest.exists():
        return sum(1 for _ in open(dest, "rb"))
    part = dest.with_name(dest.name + ".part")
    last, n = 0, 0
    if part.exists():
        data = part.read_bytes()
        data = data[: data.rfind(b"\n") + 1]  # drop a half-written last line
        part.write_bytes(data)
        lines = data.splitlines()
        n = len(lines)
        if lines:
            last = json.loads(lines[-1])["properties"]["OBJECTID"]
    page, digits = PAGE, PRECISION
    with open(part, "a", encoding="utf-8", newline="\n") as fh:
        while True:
            try:
                r = s.post(
                    f"{FEMA_LAYER}/query",
                    data={
                        "where": f"DFIRM_ID='{dfirm}' AND OBJECTID>{last}",
                        "outFields": FEMA_FIELDS,
                        "outSR": 4269,  # NAD83 longitude/latitude, as FEMA stores it (see the module docstring)
                        "orderByFields": "OBJECTID",
                        "resultRecordCount": page,
                        "geometryPrecision": digits,
                        "f": "geojson",
                    },
                    timeout=300,
                )
                r.raise_for_status()
                j = r.json()
                if "error" in j:
                    raise ValueError(str(j["error"])[:100])
            except (requests.RequestException, ValueError) as e:
                if page == 1:  # one polygon too big for the service: round its coordinates more coarsely
                    if digits <= 4:
                        raise
                    digits -= 1
                    log(f"  {dfirm}: one polygon is too large; trying {digits} decimals")
                else:
                    page = max(1, page // 2)
                    log(f"  {dfirm}: {type(e).__name__}; trying {page} polygons per request")
                time.sleep(5)
                continue
            feats = j.get("features", [])
            if not feats:
                break
            for ft in feats:
                fh.write(json.dumps(ft, separators=(",", ":")) + "\n")
            n += len(feats)
            last = feats[-1]["properties"]["OBJECTID"]
            page, digits = min(PAGE, page * 2), PRECISION  # after a smaller page worked, try larger ones again
            time.sleep(PAUSE)
    part.replace(dest)
    return n


def flood_class(zone: pd.Series, subty: pd.Series) -> pd.Series:
    """The people scripts' class from FEMA's FLD_ZONE and ZONE_SUBTY (fw, sfha, levee, x500, min, other)."""
    z = zone.fillna("").str.upper().str.strip()
    s = subty.fillna("").str.upper().str.strip()
    cls = np.select(
        [
            s.str.contains("FLOODWAY"),
            z.isin(SFHA_ZONES),
            s.str.contains("LEVEE"),
            (z == "X") & (s == "AREA OF MINIMAL FLOOD HAZARD"),
            z == "X",
        ],
        ["fw", "sfha", "levee", "min", "x500"],
        default="other",
    )
    return pd.Series(cls, index=zone.index)


def build_flood(raw: Path, out: Path, dfirms: dict[str, int]) -> dict:
    """Write out/flood_TX.gpkg (layer flood) from the downloaded GeoJSON lines, 2,000 polygons at a time."""
    import geopandas as gpd

    out.mkdir(parents=True, exist_ok=True)
    final, part = out / "flood_TX.gpkg", out / "flood_TX.gpkg.part"
    part.unlink(missing_ok=True)
    stats = {"rows": 0, "repaired": 0, "dropped_empty": 0, "classes": {}}
    first = True

    def write(feats: list) -> None:
        nonlocal first
        g = gpd.GeoDataFrame.from_features(feats, crs=4326)  # FEMA's NAD83 values, labelled 4326 (see the docstring)
        geom, fixed = repair(g.geometry.values)
        stats["repaired"] += fixed
        keep = ~shapely.is_missing(geom)
        stats["dropped_empty"] += int((~keep).sum())
        bfe = pd.to_numeric(g["STATIC_BFE"], errors="coerce")
        df = gpd.GeoDataFrame(
            {
                "cls": flood_class(g["FLD_ZONE"], g["ZONE_SUBTY"]),
                "zone": g["FLD_ZONE"],
                "subty": g["ZONE_SUBTY"],
                "bfe": bfe.where(bfe > -9000),
                "dfirm": g["DFIRM_ID"],
                "oid": g["OBJECTID"].astype("int64"),
            },
            geometry=geom,
            crs=4326,
        )[keep]
        pyogrio.write_dataframe(
            df,
            part,
            layer="flood",
            driver="GPKG",
            geometry_type="MultiPolygon",
            promote_to_multi=True,
            append=not first,
        )
        first = False
        stats["rows"] += len(df)
        for k, v in df["cls"].value_counts().items():
            stats["classes"][k] = stats["classes"].get(k, 0) + int(v)

    for i, d in enumerate(dfirms, 1):
        batch = []
        with open(raw / "nfhl" / f"{d}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                batch.append(json.loads(line))
                if len(batch) == 2000:
                    write(batch)
                    batch = []
        if batch:
            write(batch)
        if i % 20 == 0 or i == len(dfirms):
            log(f"  flood: {i}/{len(dfirms)} flood maps, {stats['rows']:,} polygons")
    part.replace(final)
    log(f"wrote {final} ({final.stat().st_size / 1e9:.2f} GB)")
    return stats


def cmd_flood(a) -> None:
    raw, out = Path(a.raw), Path(a.out)
    (raw / "nfhl").mkdir(parents=True, exist_ok=True)
    s = session()
    only = fips_list(a.counties)
    if a.no_download:
        dfirms = {
            p.stem: sum(1 for _ in open(p, "rb"))
            for p in sorted((raw / "nfhl").glob("*.jsonl"))
            if not only or any(p.stem.startswith(o) for o in only if o.isdigit())
        }
        service = {}
    else:
        info = retry(
            lambda: s.get(f"{FEMA_SERVICE}/info/iteminfo", params={"f": "pjson"}, timeout=60), what="FEMA info"
        ).json()
        service = {"published_stamp": info.get("snippet"), "layer": FEMA_LAYER}
        dfirms = fema_dfirms(s, only)
        log(
            f"{len(dfirms)} flood maps, {sum(dfirms.values()):,} polygons on the service ({service['published_stamp']})"
        )
        short = {}
        for i, (d, n) in enumerate(dfirms.items(), 1):
            got = download_dfirm(s, d, n, raw / "nfhl" / f"{d}.jsonl")
            if got != n:
                short[d] = (n, got)
            if i % 20 == 0 or i == len(dfirms):
                log(f"  downloaded {i}/{len(dfirms)} flood maps")
        if short:
            log(f"WARNING: the service changed while downloading; counts differ for {short}")
        service["count_mismatch"] = short
    if a.download_only:
        return
    t0 = time.time()
    stats = build_flood(raw, out, dfirms)
    write_sources(
        out / "flood_TX.sources.json",
        {
            "built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source": "FEMA National Flood Hazard Layer, S_FLD_HAZ_AR (public NFHL map service, layer 28), Texas",
            "licence": "U.S. Government work; no use restriction (cite FEMA, date accessed)",
            "service": service,
            "polygons_on_service": sum(dfirms.values()),
            "flood_maps": len(dfirms),
            "seconds": round(time.time() - t0),
            **stats,
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, outdir in [("parcels", "parcels"), ("values", "parcels"), ("flood", "flood")]:
        q = sub.add_parser(name)
        q.add_argument("--raw", default=str(config.P / "raw" / "people"), help="download folder")
        q.add_argument("--out", default=str(config.P / "data" / outdir), help="output folder")
        q.add_argument("--counties", help="FIPS (3 or 5 digits) or county names, comma separated; default all")
        q.add_argument("--download-only", action="store_true")
        q.add_argument("--no-download", action="store_true", help="use only the files already in --raw")
        if name != "flood":
            q.add_argument(
                "--keep-unzipped", action="store_true", help="keep the unzipped geodatabase (6.3 GB) in --raw"
            )
    a = p.parse_args()
    if a.cmd == "flood":
        cmd_flood(a)
    else:
        cmd_parcels_or_values(a, a.cmd)


if __name__ == "__main__":
    main()
