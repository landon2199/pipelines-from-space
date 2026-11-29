"""Lock the EXPLORE / CONFIRM split (exploratory, Oct 25, 2026): honest screening, step 1.

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_I.txt (Block 1); exploratory. The logic and
the seed are the logged ones; nothing was improved.

What it does
  Cuts Texas into whole 25 km blocks (the block size of the D50 rule, from the correlogram), gives each block the ecoregion
  that holds most of its corridor ground, and within each such ecoregion (taken in alphabetical order) deals the blocks in a random
  order from numpy default_rng(392) to EXPLORE until the running km before a block reaches 60% of that ecoregion's km; the rest
  are CONFIRM. It uses no outcome value: only segment ids, x/y, ecoregion and ground km. Whole blocks stay together, so the two
  halves are spatially separate.

Inputs
  --features: C_features.parquet (segment_id, ecoregion, x, y, ground_km used; default: the saved one, read only);
  results/every_pipeline_record/headline_D50/sharing.csv and correlogram.csv (read as plain files: the cache is never rebuilt,
  and the script stops if sharing.csv is missing).

Outputs, in the folder named by --out: I_split.csv (segment_id, block, half; 296,191 rows), run_log_I_split_rebuild.txt,
provenance_I_split.json. The SHA-256 of I_split.csv is printed; the locked value is
1ffc1e0b77f320a3375f288607be1326d11818c6dff26d1e3f351439cf153dd7.

Usage: python analysis/exploration/i_split.py [--out FOLDER] [--features PARQUET]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_I.txt is in it (the saved split is never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose. i_screen.py and i_candidates_pool.py read the split from --out (or --split).
Seeds: default_rng(392). Run time: under a minute.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ecoregion_bootstrap as eb  # noqa: E402
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from i_setup import EPR_OUT, ORIGINAL, SPLIT_SHA256  # noqa: E402

D50 = EPR_OUT / "headline_D50"


def make_split(f):
    """Block 1 of the log. f needs segment_id, ecoregion, x, y, ground_km. Returns (the split table, the block table)."""
    assert f["segment_id"].is_unique and len(f) == 296191
    sharing = D50 / "sharing.csv"
    if not sharing.exists():
        raise SystemExit(
            f"{sharing} is missing; this script will not rebuild it (the saved cache is the map's dataset)"
        )
    sh = pd.read_csv(sharing).set_index("segment_id")  # the map dataset's x/y, as vulnerability() uses them
    assert np.allclose(f["x"], f["segment_id"].map(sh["x"])) and np.allclose(f["y"], f["segment_id"].map(sh["y"]))
    _, block_km = eb.block_size(pd.read_csv(D50 / "correlogram.csv"))
    print(f"block_km = {block_km}")
    xy = f[["x", "y"]].to_numpy(float)
    assert np.isfinite(xy).all()
    f = f.copy()
    f["block"] = eb.spatial_blocks(xy, block_km)
    print(f"segments {len(f):,}; blocks {f['block'].nunique():,}; ground km {f['ground_km'].sum():,.0f}")

    # majority ecoregion of each block, by ground km (ties: alphabetical first)
    bk = f.groupby(["block", "ecoregion"])["ground_km"].sum().reset_index()
    bk = bk.sort_values(["block", "ground_km", "ecoregion"], ascending=[True, False, True]).drop_duplicates("block")
    blocks = (
        f.groupby("block")["ground_km"]
        .sum()
        .rename("km")
        .to_frame()
        .join(bk.set_index("block")["ecoregion"].rename("block_eco"))
    )

    # stratified random assignment of whole blocks: within each majority ecoregion (sorted), a random order of blocks from
    # default_rng(392); blocks go to EXPLORE while the running km before the block is under 60% of that stratum's km.
    rng = np.random.default_rng(392)
    half = pd.Series("CONFIRM", index=blocks.index)
    for eco in sorted(blocks["block_eco"].unique()):
        b = blocks[blocks["block_eco"] == eco].sort_index()
        order = b.index.to_numpy()[rng.permutation(len(b))]
        before = np.r_[0, np.cumsum(b.loc[order, "km"].to_numpy())[:-1]]
        half.loc[order[before < 0.6 * b["km"].sum()]] = "EXPLORE"
    blocks["half"] = half
    f["half"] = f["block"].map(half)
    return f, blocks


def report(f, blocks):
    print("\nkm of corridor ground per half, by BLOCK-majority ecoregion (the stratum):")
    t = blocks.pivot_table(index="block_eco", columns="half", values="km", aggfunc="sum").fillna(0)
    t["blocks"] = blocks.groupby("block_eco").size()
    t["explore_share"] = t["EXPLORE"] / (t["EXPLORE"] + t["CONFIRM"])
    print(t.round(3).to_string())
    print("\nkm of corridor ground per half, by each SEGMENT's own ecoregion:")
    t2 = f.pivot_table(index="ecoregion", columns="half", values="ground_km", aggfunc="sum").fillna(0)
    t2["explore_share"] = t2["EXPLORE"] / (t2["EXPLORE"] + t2["CONFIRM"])
    t2.loc["Texas"] = [
        t2["CONFIRM"].sum(),
        t2["EXPLORE"].sum(),
        t2["EXPLORE"].sum() / (t2["EXPLORE"].sum() + t2["CONFIRM"].sum()),
    ]
    print(t2.round(3).to_string())
    print("\nsegments and blocks per half:")
    print(f.groupby("half").agg(segments=("segment_id", "size"), blocks=("block", "nunique")).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument("--features", type=Path, default=None, help="C_features.parquet (default: the saved one)")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_I.txt"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_I.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_I.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    feats = a.features or cfg.R / ORIGINAL / "C_features.parquet"
    out.mkdir(parents=True, exist_ok=True)
    with logged_run(
        out,
        "run_log_I_split_rebuild.txt",
        inputs={"C_features": feats, "sharing": D50 / "sharing.csv", "correlogram": D50 / "correlogram.csv"},
        script=__file__,
        json_name="provenance_I_split.json",
    ):
        f = pd.read_parquet(feats, columns=["segment_id", "ecoregion", "x", "y", "ground_km"])
        f, blocks = make_split(f)
        p = out / "I_split.csv"
        f[["segment_id", "block", "half"]].to_csv(p, index=False)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        print(
            f"wrote I_split.csv: {len(f):,} rows; SHA-256 {sha} ({'matches' if sha == SPLIT_SHA256 else 'DOES NOT match'} "
            "the locked split)"
        )
        report(f, blocks)


if __name__ == "__main__":
    main()
