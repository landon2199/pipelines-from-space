"""Let the results server explore: start a fresh copy over stdio, ask it a run of open questions through its tools,
verify every answer, and keep the transcript.

Usage: python explore_session.py [out.md]   (default outputs/results/exploration_2026-10-12/tool_session.md)
"""

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import R  # noqa: E402

SERVER = Path(__file__).resolve().parent / "geog392_mcp_server.py"
QUESTIONS = [
    ("How is the pipe measured, and what is left out?", "left_out", {}),
    ("Statewide, every pipeline", "network_summary", {"measure": "% of nearby NDVI", "by": "statewide"}),
    ("Which ecoregions differ?", "network_summary", {"measure": "% of nearby NDVI", "by": "ecoregion"}),
    (
        "As plant cover lost (% of what grows there)",
        "network_summary",
        {"measure": "% of nearby plant cover", "by": "ecoregion"},
    ),
    ("Does the product carried matter?", "network_summary", {"measure": "% of nearby NDVI", "by": "commodity_group"}),
    ("Gathering, transmission, distribution?", "network_summary", {"measure": "% of nearby NDVI", "by": "service"}),
    ("Do abandoned lines heal?", "network_summary", {"measure": "% of nearby NDVI", "by": "status"}),
    (
        "Does a badly mapped line hide the strip?",
        "network_summary",
        {"measure": "% of nearby NDVI", "by": "location_accuracy"},
    ),
    ("Pipe size", "network_summary", {"measure": "plant-cover points", "by": "diameter_class"}),
    ("Since 2008", "network_record", {}),
    ("The needles", "needles", {}),
    (
        "The 20 segments that are most bare against their nearby land (every pipeline)",
        "query_zones",
        {
            "sql": "SELECT segment_id, ecoregion, commodity_group, diameter_class, status, ROUND(gap_s2, 3) AS gap_s2, "
            "ROUND(comparison_ndvi, 3) AS nearby_ndvi, strip_appeared, lat, lon FROM network_segments "
            "WHERE gap_s2 IS NOT NULL ORDER BY gap_s2 LIMIT 20",
            "max_rows": 20,
        },
    ),
    (
        "Where are the new strips, and when?",
        "query_zones",
        {
            "sql": "SELECT ecoregion, CAST(strip_appeared AS INTEGER) AS spring, COUNT(*) AS segments FROM network_segments "
            "WHERE strip_appeared IS NOT NULL GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 15",
            "max_rows": 15,
        },
    ),
]


async def main(out: Path):
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    lines = ["# The results server explores (fresh copy, every pipeline)", ""]
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            for q, tool, args in QUESTIONS:
                res = await s.call_tool(tool, args)
                text = res.content[0].text if res.content else ""
                v = (await s.call_tool("verify", {})).content[0].text
                lines += [
                    f"## {q}",
                    f"`{tool}` {args if args else ''}",
                    "",
                    "```",
                    text.strip(),
                    "```",
                    f"verify: {v}",
                    "",
                ]
                print(f"{q}: {v[:60]}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "exploration_2026-10-12" / "tool_session.md"))
