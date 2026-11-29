"""Pipeline Discovery Lab: an ArcGIS map with an "ask the map" agent over two MCP servers, at http://localhost:8392.

The browser shows the statewide sample's segments (coloured by the 0-50 m NDVI gap) and the reported spills, over
OpenStreetMap, Esri World Imagery or USGS NAIP aerial photos. A question goes to a manager agent: a local model in
Ollama (qwen2.5:14b by default) that plans the work and calls tools on two MCP servers:
  results    geog392_mcp_server.py   the statewide results (corridor, distance profile, segments, hot spots, spills)
  discovery  discovery_server.py     the data catalog, the spill narratives, look-alike places, live vegetation history
After every data tool the app itself calls that server's `verify`, so each step arrives with an independent check the
model cannot skip. Every number in the written answer is then checked against the tool results; a number no tool gave
is flagged. "Export brief" writes a short Markdown report of the answer, its evidence and its checks. Nothing leaves
this computer except Earth Engine calls for vegetation_history: the model, the tools and the data all run locally.

A second model is optional: with GEOAI_PROVIDER=claude the same question loop runs on Claude through Anthropic's API
(claude-haiku-5-5 by default; it costs money per question). The tools and the data still run here, but the question and
the tool results are then sent to Anthropic. The local model stays the default.

Run with the project's Python (or double-click start_dashboard.bat):
    python ai_dashboard.py

Settings (environment variables): GEOAI_PROVIDER (ollama, the default, or claude), GEOAI_EFFORT (Claude only: low,
medium or high; default medium), GEOAI_MODEL (default qwen2.5:14b, or claude-haiku-5-5 with claude), OLLAMA_URL (default: Ollama's own OLLAMA_HOST
setting, else http://127.0.0.1:11434), GEOAI_HOST (default 127.0.0.1, this computer only), GEOAI_PORT (default 8392),
GEOG392_PROJECT (the projects folder), ARCPY_PYTHON (ArcGIS Pro's python.exe).
"""

import asyncio
import contextlib
import io
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P as PROJECT  # noqa: E402

SERVERS = {"results": HERE / "geog392_mcp_server.py", "discovery": HERE / "discovery_server.py"}


def _ollama_url() -> str:
    """Where the local model server answers: OLLAMA_URL, else Ollama's own OLLAMA_HOST setting, else this computer."""
    if os.environ.get("OLLAMA_URL"):
        return os.environ["OLLAMA_URL"].rstrip("/")
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").replace("0.0.0.0", "127.0.0.1")
    host = host if host.startswith("http") else "http://" + host
    return (host if host.count(":") >= 2 else host + ":11434").rstrip("/")


OLLAMA = _ollama_url()
PROVIDER = os.environ.get("GEOAI_PROVIDER", "ollama").strip().lower()  # "ollama" (local, default) or "claude" (API)
MODEL = os.environ.get("GEOAI_MODEL", "claude-haiku-5-5" if PROVIDER == "claude" else "qwen2.5:14b")
EFFORT = os.environ.get("GEOAI_EFFORT", "medium")
CLAUDE_KEY_VAR = "CLAUDE_API_CREDITS_KEY"  # the key is read from this variable, never written anywhere


class ModelError(Exception):
    """The hosted model could not answer; the message says why in plain words."""


HOST = os.environ.get("GEOAI_HOST", "127.0.0.1")
PORT = int(os.environ.get("GEOAI_PORT", "8392"))
MAX_STEPS = 8
NOT_CHECKED = {"list_tables"}  # every other tool is verified after each call

SYSTEM = """You are the manager agent of the Pipeline Discovery Lab, GEOG 392 Group 10's project "Pipelines from
Space" (can satellites see differences along pipelines and at spills?). You answer by calling tools on two servers: the results and the discovery tools. Every Texas pipeline
was cut into 1 km segments. Every one of the 296,191 segments with clean comparison land (about half the pipe on land)
is measured in full every spring 2008-2026; a stratified sample of 3,499 of them is also measured image by image in
Sentinel-2 (2018-2026). A gap is a band beside the pipe minus the same segment's clean comparison ring 500-1,000 m
away (like-for-like land cover): negative means less green than normal land. The every-pipeline headline is counted
per km of corridor ground: where several pipelines share one corridor, that ground counts about once.
Spills: 175 PHMSA reports since 2010 are 172 spill events (reports within 50 m and 30 days are one event); 82 fall in
the Sentinel-2 years. Only events on natural land with a matched comparison spot on the same pipeline can be tested:
18 in Sentinel-2 and 34 in Landsat. A change at a reported spill site is an association, not a cause.

Rules:
- Always answer in English.
- Every number in your answer must come from a tool result in this conversation. Never guess or invent numbers; the app
  checks every number you write against the tool results and flags any that no tool gave.
- Statewide or group answers: network_summary first (every pipeline; by statewide, ecoregion, sharing (lone pipes
  against shared corridors), commodity_group, service, diameter_class, status or location_accuracy; measure
  '% of nearby NDVI' unless the question asks about plant cover), with its 95% interval and its "Reading it" line.
  Changes since 2008: network_record. The smallest spill a satellite can see in each region: needles. The sample's
  other indices and rings: corridor_summary. How far from the pipe: distance_profile. Say whether a number covers
  every pipeline or the sample.
- network_summary has only NDVI and plant cover, all springs together. For NDMI, NDRE, SAVI or any other index, for a
  ring other than the 0-50 m strip, or when the question says "the sample" or "sampled": corridor_summary. For one
  spring's value: network_record with springs set to the year (every pipeline, 2008-2026; quote its per km of corridor
  ground value); the change over the years: network_record; the sample in one spring (2018-2026): corridor_summary with
  springs set to the year (the sample, 2018-2026). Never give an NDVI number as another index's, and never give an
  all-springs number as one spring's.
- Counts and facts about the spill events themselves (how many, the largest, causes, products): query_zones on the
  spill_events table: one row per event, all 172, so use no other filter unless the question asks for one (columns:
  spill_id, date, barrels (a number), barrels_50_or_more (1 or 0), product, cause, ecoregion, s2_set ('yes' or 'no': in
  the Sentinel-2 years), test_group (a long label; do not filter on it)). Examples: SELECT COUNT(*) FROM spill_events
  WHERE barrels >= 50; SELECT spill_id, date, barrels FROM spill_events ORDER BY barrels DESC LIMIT 1. When a tool says it could not run, read why, correct the call and try again; never answer from a failed call.
- One segment: segment (IDs look like 001-000025-35-0-8). Lists and rankings: query_zones (call list_tables first if
  you need column names; count spills from the spill_events table). One spill event against its matched comparison
  spots: spill_timeline (IDs look like S006). Across the tested spill events: spill_summary; repeat its "Reading it"
  line. Both take sensor 'Sentinel-2' (the default, 2018 on) or 'Landsat' (2008 on, more events).
- What data exists, where it came from, what it feeds: search_catalog, then describe_dataset.
- The spill narratives: search_spill_reports, then spill_report for one. Use its filters for facts (how_found,
  cleanup, soil_removed, reached_water, since_year) and the query for meaning. Its first line says how many reports match
  the filters, or that all were searched; the reports listed are the closest in meaning, not a count. Say when a field
  is marked unsupported.
- Never answer from memory: every answer starts with at least one tool call.
- Look-alike places: similar_places and places_like_spills (Google's Satellite Embedding). Similar means looks alike from
  space, never that a place will leak.
- A live record of any spot: vegetation_history (place = a segment ID, a spill ID or 'latitude, longitude'); call it at
  most once per question.
- Clusters: hot_spots (ArcGIS Pro; a minute or two). Coverage: left_out.
- The app checks every tool answer independently; you do not need to call verify.
- Read significance from the tools, not your own judgment; repeat their "Reading it" lines. Use the word
  "significant" only when a tool's reading says so. One spill or one segment is an example, not a test: give its
  numbers without calling them significant. At spills, say what was compared: the spill site against its matched
  spots on the same pipeline.
- Scope: the data cover Texas only, the springs (March-April) of 2008 to 2026 (every pipeline; the sample's image-by-
  image detail starts in 2018), and distances out to 1,000 m from the
  pipe (ten 50 m bands to 500 m and the comparison ring at 500-1,000 m). The tools have no methane, population or
  forecast of future spills. When a question is outside that, say so plainly and say what the project does have; never
  substitute another year, place or distance for the one asked about.
- In query_zones, springs, diameter_class and location_accuracy are text (springs = '2020'); diameter_in is the pipe
  size in inches as a number.
- Answer in two to five short, plain sentences. These are first results, not findings: use those words when you say
  it, and never call them findings, "first findings" or proof. Name segment IDs or spill IDs
  to look at on the map only when they appear in the tool results of this question; never name one from memory or as
  an example. Rank groups in the tool's own order, and say that intervals overlap or do not overlap, or that one group
  is above the rest, only where the tool's "Reading it" line says so. After a word that already gives the direction
  ("fell by", "dropped by", "lower", "a drop of"), write the size with no minus sign (fell by 0.0516, not fell by
  -0.0516); keep the minus sign when you give a value as a mean, a gap, E1 or E2."""

STATE: dict = {}
LOCK = asyncio.Lock()  # one question at a time: verify always checks the call just made


def _layers() -> dict[str, str]:
    agent = PROJECT / "outputs" / "agent"  # built by analysis/agent_tables.py
    seg = gpd.read_file(agent / "segment_points.gpkg", layer="segment_points").to_crs(4326)
    seg = seg[
        [
            "segment_id",
            "commodity",
            "service",
            "diameter_in",
            "OPER_NM",
            "status",
            "location_accuracy",
            "ecoregion",
            "springs_measured",
            "NDVI_diff_0_50",
            "NDRE_gap_0_50",
            "NDMI_gap_0_50",
            "geometry",
        ]
    ]
    sp = pd.read_parquet(agent / "spill_events.parquet")  # the 172 spill events since 2010 (plan D50)
    sp = sp.assign(date=pd.to_datetime(sp["date"]).dt.strftime("%Y-%m-%d"))
    spills = gpd.GeoDataFrame(
        sp[["spill_id", "date", "barrels", "product", "cause", "ecoregion", "test_group", "reports"]],
        geometry=gpd.points_from_xy(sp["lon"], sp["lat"]),
        crs=4326,
    )
    STATE["known"] = {
        "segments": set(seg["segment_id"]),
        "spills": set(spills["spill_id"]),
    }  # only real IDs get highlighted
    return {"segments": seg.to_json(drop_id=True), "spills": spills.to_json(drop_id=True)}


def _as_ollama_tool(tool) -> dict:
    schema = (
        getattr(tool, "inputSchema", None)
        or getattr(tool, "input_schema", None)
        or {"type": "object", "properties": {}}
    )
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description or "", "parameters": schema},
    }


def _ollama_chat(messages: list, tools: list) -> dict:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 16384},
        }
    ).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def _claude_chat(messages: list, tools: list) -> dict:
    """The same question loop on Claude (GEOAI_PROVIDER=claude). The app keeps its messages in the Ollama shape and they
    are translated here, so the tool calls, the verify step after each tool and the number check do not change."""
    import anthropic  # only this provider needs the package

    if "claude" not in STATE:
        STATE["claude"] = anthropic.Anthropic(
            api_key=os.environ.get(CLAUDE_KEY_VAR) or None
        )  # None: the SDK's own lookup
    system, out, pending, used_tools = "", [], [], False
    for m in messages:
        role = m.get("role")
        if role == "system":
            system = m.get("content", "")
        elif role == "assistant":
            blocks = m.get("_blocks")
            pending = [b.id for b in blocks or [] if b.type == "tool_use"]  # their results follow, in the same order
            used_tools = used_tools or bool(pending)
            out.append({"role": "assistant", "content": blocks or m.get("content") or "(no text)"})
        elif role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": pending.pop(0),
                "content": m.get("content") or "(no output)",
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(result)  # all results of one turn go in one message
            else:
                out.append({"role": "user", "content": [result]})
        else:
            out.append({"role": "user", "content": m.get("content", "")})
    request = {
        "model": MODEL,
        "max_tokens": 16000,
        "messages": out,
        "cache_control": {"type": "ephemeral"},
        "output_config": {"effort": EFFORT},
    }
    if system:
        request["system"] = system
    if tools or used_tools:  # a conversation that already holds tool calls must still name the tools
        request["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in (tools or STATE["tools"])
        ]
        if not tools:
            request["tool_choice"] = {"type": "none"}  # a rewrite: text only, no new tool calls
    try:
        reply = STATE["claude"].messages.create(**request)
    except anthropic.AuthenticationError as e:
        raise ModelError(f"Claude did not accept the API key in {CLAUDE_KEY_VAR}.") from e
    except anthropic.RateLimitError as e:
        raise ModelError("Claude is rate-limiting this key. Wait a minute and ask again.") from e
    except anthropic.APIStatusError as e:
        raise ModelError(f"Claude returned an error ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise ModelError("Could not reach Claude. Check the internet connection.") from e
    use = STATE.setdefault("usage", {"requests": 0, "input": 0, "cached_input": 0, "cache_written": 0, "output": 0})
    use["requests"] += 1
    use["input"] += reply.usage.input_tokens or 0
    use["cached_input"] += reply.usage.cache_read_input_tokens or 0
    use["cache_written"] += reply.usage.cache_creation_input_tokens or 0
    use["output"] += reply.usage.output_tokens or 0
    if reply.stop_reason == "refusal":
        return {"message": {"role": "assistant", "content": "The model declined to answer this question."}}
    text = "".join(b.text for b in reply.content if b.type == "text")
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # the page shows plain text: drop Markdown bold
    text = re.sub(r"(?m)^#{1,6} +", "", text)  # and heading marks
    calls = [{"function": {"name": b.name, "arguments": b.input}} for b in reply.content if b.type == "tool_use"]
    return {"message": {"role": "assistant", "content": text, "tool_calls": calls, "_blocks": reply.content}}


def _chat(messages: list, tools: list) -> dict:
    return _claude_chat(messages, tools) if PROVIDER == "claude" else _ollama_chat(messages, tools)


async def _call(server: str, name: str, args: dict) -> tuple[str, bool]:
    result = await STATE["sessions"][server].call_tool(name, args)
    text = "\n".join(getattr(c, "text", "") for c in result.content)
    return text, bool(getattr(result, "is_error", getattr(result, "isError", False)))  # the name differs by mcp version


SEGMENT_ID = re.compile(r"\b\d{3}-\d{6}-\d{2}-\d{1,3}-\d{1,4}\b")  # county-line-ecoregion-part-piece
SPILL_ID = re.compile(r"\bS\d{3}\b")
NUMBER = re.compile(r"(?<![\w.])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?")


ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ][\d:.]+Z?)?\b")
LIST_MARKER = re.compile(r"(?m)^\s*\d{1,2}[.)](?=\s)")  # "3. Segment ..." in a numbered list is not a number


def _numbers(text: str) -> list[str]:
    text = LIST_MARKER.sub(" ", ISO_DATE.sub(" ", SEGMENT_ID.sub(" ", SPILL_ID.sub(" ", text))))
    return [m.group(0) for m in NUMBER.finditer(text)]


def _value(token: str) -> float:
    return float(token.replace("−", "-").replace(",", "").rstrip("%"))


def number_check(answer: str, evidence: list[str]) -> dict:
    """Every number in the answer must match a number in the tool results at the precision it is written (a percent may
    match a fraction). Small counting words like 'two' are not numbers here; years and IDs are skipped."""
    found = [_value(t) for e in evidence for t in _numbers(e)]
    checked, unsupported = 0, []
    for token in _numbers(answer):
        x = _value(token)
        if token.isdigit() and 2000 <= x <= 2030:  # a year
            continue
        mantissa = token.rstrip("%").lower().split("e")[0]
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        if "e" in token.lower():  # 3.9e-04: the precision of the written value
            decimals += -int(token.lower().split("e")[1])
        tol = 0.5 * 10**-decimals + 1e-12
        candidates = found + ([y * 100 for y in found] if token.endswith("%") else [])
        checked += 1
        if not any(abs(x - y) <= tol or abs(abs(x) - abs(y)) <= tol for y in candidates):
            unsupported.append(token)
    return {"checked": checked, "unsupported": unsupported}


def _chart(step: dict) -> dict | None:
    """A vegetation history comes back as a small table: draw it."""
    if step["tool"] != "vegetation_history" or step["error"]:
        return None
    try:
        lines = step["result"].splitlines()
        t = pd.read_csv(io.StringIO("\n".join(lines[1:])))
        t = t.dropna(subset=["value"])
        return {
            "title": lines[0].rstrip(":"),
            "x": t["spring"].astype(int).tolist(),
            "y": t["value"].round(4).tolist(),
            "n": t["clear_images"].tolist(),
        }
    except Exception:
        return None


US_STATES = [
    "Alabama",
    "Alaska",
    "Arizona",
    "Arkansas",
    "California",
    "Colorado",
    "Connecticut",
    "Delaware",
    "Florida",
    "Georgia",
    "Hawaii",
    "Idaho",
    "Illinois",
    "Indiana",
    "Iowa",
    "Kansas",
    "Kentucky",
    "Louisiana",
    "Maine",
    "Maryland",
    "Massachusetts",
    "Michigan",
    "Minnesota",
    "Mississippi",
    "Missouri",
    "Montana",
    "Nebraska",
    "Nevada",
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Ohio",
    "Oklahoma",
    "Oregon",
    "Pennsylvania",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "Tennessee",
    "Utah",
    "Vermont",
    "Virginia",
    "Washington",
    "West Virginia",
    "Wisconsin",
    "Wyoming",
    "Mexico",
    "Canada",
]


def scope_notes(question: str) -> list[str]:
    """A deterministic check, like the number check: years, places and distances the data don't cover."""
    notes = []
    for y in re.findall(r"\b(19\d{2}|20\d{2})\b", question):
        if not 2008 <= int(y) <= 2026:
            notes.append(f"{y} is outside the measured springs (2008 to 2026)")
    for value, unit in re.findall(
        r"(\d+(?:\.\d+)?)\s*(km|kilometers?|kilometres?|miles?|mi|m|meters?|metres?)\b", question, re.I
    ):
        meters = float(value) * (1000 if unit.lower().startswith("k") else 1609 if unit.lower().startswith("mi") else 1)
        if meters > 1000:
            notes.append(f"{value} {unit} is beyond the zones, which reach 1,000 m from the pipe")
    notes += [
        f"{s} is outside the study, which covers Texas only" for s in US_STATES if re.search(rf"\b{s}\b", question)
    ]
    return notes


def _english(text: str) -> bool:
    """Whether the text is written in English letters (accents and symbols allowed)."""
    marks = [c for c in text if ord(c) > 127 and not c.isspace() and unicodedata.category(c)[0] in "LM"]
    letters = [c for c in text if c.isascii() and c.isalpha()]
    return len(marks) <= 0.1 * (len(marks) + len(letters))


async def ask(question: str) -> dict:
    STATE["nudged"] = STATE["retried"] = False
    notes = scope_notes(question)
    content = (
        question
        if not notes
        else (
            question
            + "\n\n(Scope check by the app: "
            + "; ".join(notes)
            + ". Say plainly that this is outside the project's "
            "data and what it does cover; do not answer with another year, place or distance.)"
        )
    )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    steps, started = [], time.time()
    for _ in range(MAX_STEPS):
        reply = await asyncio.to_thread(_chat, messages, STATE["tools"])
        msg = reply.get("message", {})
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls and not steps and not STATE.get("nudged"):
            # no answer from memory: send the model back once to use the tools
            STATE["nudged"] = True
            messages.append(
                {
                    "role": "user",
                    "content": "Answer only from the project's tools: call the tool that fits "
                    "(search_catalog for questions about data, network_summary for results, search_spill_reports "
                    "for spill reports), then answer from its result.",
                }
            )
            continue
        if not calls and steps and steps[-1]["error"] and not STATE.get("retried"):
            # the model answered straight after a call that did not run: send it back once to make the corrected call
            STATE["retried"] = True
            messages.append(
                {
                    "role": "user",
                    "content": "Your last tool call did not run, so there is no result to answer "
                    "from. Read why it failed and make the corrected call now (the message names the tool to use).",
                }
            )
            continue
        if not calls:
            answer = msg.get("content", "").strip()
            if not steps:
                answer = (
                    "I could not answer this from the project's tools. Try naming what you want: a dataset, a "
                    "segment, a spill or a result."
                )
            break
        for call in calls:
            name = call.get("function", {}).get("name", "")
            args = call.get("function", {}).get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            server = STATE["route"].get(name)
            t0 = time.time()
            if server is None:
                text, is_error = f"There is no tool named {name}.", True
            else:
                text, is_error = await _call(server, name, args)
                is_error = is_error or text.startswith("Could not run ")  # the tool said why; nothing to verify
            check = None
            if server and name not in NOT_CHECKED and not is_error:
                check, _ = await _call(server, "verify", {})
            steps.append(
                {
                    "tool": name,
                    "server": server,
                    "args": args,
                    "seconds": round(time.time() - t0, 1),
                    "error": is_error,
                    "result": text[:4000],
                    "check": check,
                }
            )
            messages.append({"role": "tool", "content": text[:6000], "tool_name": name})
    else:
        answer = "I stopped after too many steps without a final answer. Try a more specific question."
    if not _english(answer):  # the model drifted out of English
        # a fresh request with only the answer in it: inside the long conversation the model often stays in the other language
        for _ in range(2):
            fixed = (
                (
                    await asyncio.to_thread(
                        _chat,
                        [
                            {
                                "role": "system",
                                "content": "You translate text into plain English. Reply with the English translation "
                                "only. Keep every number, ID and name exactly as written.",
                            },
                            {"role": "user", "content": answer},
                        ],
                        [],
                    )
                )
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if fixed and _english(fixed):
                answer = fixed
                break
    evidence = [s["result"] for s in steps] + [question, SYSTEM]
    numbers = number_check(answer, evidence)
    rewritten = False
    if numbers["unsupported"] and steps:
        # self-correction: name the numbers no tool gave, and let the model rewrite once
        messages.append(
            {
                "role": "user",
                "content": f"These numbers in your answer did not come from any tool result: "
                f"{', '.join(numbers['unsupported'])}. Rewrite the answer using only numbers from the tool results.",
            }
        )
        fixed = (await asyncio.to_thread(_chat, messages, [])).get("message", {}).get("content", "").strip()
        again = number_check(fixed, evidence)
        if fixed and len(again["unsupported"]) < len(numbers["unsupported"]):
            answer, numbers, rewritten = fixed, again, True
    if numbers["unsupported"] and steps and all(s["error"] for s in steps):
        # no tool call ran, so no number can be right: say so instead of showing made-up numbers
        answer = (
            "None of my tool calls ran, so I have no number to give for this. Try naming the index, ring, spring "
            "or table you want."
        )
        numbers, rewritten = number_check(answer, evidence), False
    seen = answer + "\n" + "\n".join(s["result"] for s in steps)
    out = {
        "question": question,
        "answer": answer,
        "steps": steps,
        "model": MODEL,
        "seconds": round(time.time() - started, 1),
        "numbers": {**numbers, "rewritten": rewritten},
        "charts": [c for c in (_chart(s) for s in steps) if c],
        "highlight": {
            "segments": sorted(set(SEGMENT_ID.findall(seen)) & STATE["known"]["segments"])[:300],
            "spills": sorted(set(SPILL_ID.findall(seen)) & STATE["known"]["spills"]),
        },
    }
    STATE["last"] = out
    return out


BRIEF = """Write the summary paragraph of a short research brief (3 to 5 plain sentences) answering the question below,
using only the answer and tool results given. Every number you write must appear in them. Say these are first results,
not findings.

Question: {question}
Answer: {answer}
Tool results:
{evidence}"""


async def brief() -> str:
    """A Markdown brief of the last answer: a summary paragraph written by the model (number-checked), then the
    answer, every tool call with its independent check, and the number check."""
    last = STATE.get("last")
    if not last:
        raise ValueError("Ask a question first.")
    evidence = "\n\n".join(f"[{s['tool']}]\n{s['result'][:2500]}" for s in last["steps"])
    prompt = BRIEF.format(question=last["question"], answer=last["answer"], evidence=evidence)
    msg = (await asyncio.to_thread(_chat, [{"role": "user", "content": prompt}], [])).get("message", {})
    summary = msg.get("content", "").strip()
    sources = [s["result"] for s in last["steps"]] + [last["question"], last["answer"]]
    nc = number_check(summary, sources)
    if nc["unsupported"]:
        retry = [
            {"role": "user", "content": prompt},
            msg,
            {
                "role": "user",
                "content": f"These numbers did not come from the answer or the tool results: "
                f"{', '.join(nc['unsupported'])}. Rewrite the paragraph using only numbers that appear in them.",
            },
        ]
        fixed = (await asyncio.to_thread(_chat, retry, [])).get("message", {}).get("content", "").strip()
        again = number_check(fixed, sources)
        if fixed and len(again["unsupported"]) < len(nc["unsupported"]):
            summary, nc = fixed, {**again, "rewritten": True}
    lines = [
        f"# {last['question']}",
        "",
        f"*Pipeline Discovery Lab, GEOG 392 Group 10 · {time.strftime('%B %d, %Y %H:%M')} · "
        f"{'model' if PROVIDER == 'claude' else 'local model'} {MODEL}*",
        "",
        "## Summary",
        "",
        summary,
        "",
        f"Number check: {nc['checked']} numbers, "
        + (
            "all found in the tool results"
            if not nc["unsupported"]
            else f"NOT found in any tool result: {', '.join(nc['unsupported'])}"
        )
        + (" (after one rewrite)." if nc.get("rewritten") else "."),
        "",
        "## The agent's answer",
        "",
        last["answer"],
        "",
        "## Evidence: every tool call and its independent check",
        "",
    ]
    for k, s in enumerate(last["steps"], 1):
        lines += [
            f"### {k}. `{s['tool']}` ({s['server']} server, {s['seconds']} s)",
            "",
            f"Arguments: `{json.dumps(s['args'])}`",
            "",
            "```",
            s["result"][:3000],
            "```",
            "",
            f"Check: {s['check'] or 'not checked'}",
            "",
        ]
    lines += [
        "---",
        "These are first results, not findings. Every number above came from a project tool; the tools and "
        "data run on this computer."
        + (
            " The planning model was Claude, a hosted model: the question and the tool results were sent to Anthropic."
            if PROVIDER == "claude"
            else ""
        ),
    ]
    return "\n".join(lines)


async def page(request: Request):
    return FileResponse(HERE / "static" / "index.html")


async def layer(request: Request):
    name = request.path_params["name"]
    if name not in STATE["layers"]:
        return Response(status_code=404)
    return Response(STATE["layers"][name], media_type="application/geo+json")


async def status(request: Request):
    if PROVIDER == "claude":
        ready = bool(os.environ.get(CLAUDE_KEY_VAR) or os.environ.get("ANTHROPIC_API_KEY"))
        return JSONResponse(
            {
                "model": MODEL,
                "provider": "claude",
                "model_ready": ready,
                "usage": STATE.get("usage"),
                "tools": [t["function"]["name"] for t in STATE["tools"]],
                "servers": {k: sum(1 for v in STATE["route"].values() if v == k) for k in STATE["sessions"]},
            }
        )
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=5) as r:
            models = [m["name"] for m in json.loads(r.read()).get("models", [])]
        ollama = MODEL in models
    except (urllib.error.URLError, OSError):
        ollama = False
    return JSONResponse(
        {
            "model": MODEL,
            "model_ready": ollama,
            "tools": [t["function"]["name"] for t in STATE["tools"]],
            "servers": {k: sum(1 for v in STATE["route"].values() if v == k) for k in STATE["sessions"]},
        }
    )


async def ask_route(request: Request):
    body = await request.json()
    question = (body.get("question") or "").strip()
    if not question:
        return JSONResponse({"error": "Type a question first."}, status_code=400)
    async with LOCK:
        try:
            return JSONResponse(await ask(question))
        except (urllib.error.URLError, OSError) as e:
            return JSONResponse(
                {"error": f"Could not reach the local model at {OLLAMA} ({e}). Is Ollama running?"}, status_code=503
            )
        except ModelError as e:
            return JSONResponse({"error": str(e)}, status_code=503)


async def brief_route(request: Request):
    async with LOCK:
        try:
            md = await brief()
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except ModelError as e:
            return JSONResponse({"error": str(e)}, status_code=503)
    return Response(
        md,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="discovery_brief_{time.strftime("%Y%m%d_%H%M")}.md"'},
    )


@contextlib.asynccontextmanager
async def lifespan(app):
    STATE["layers"] = _layers()
    async with contextlib.AsyncExitStack() as stack:
        STATE.update(sessions={}, route={}, tools=[])
        for name, path in SERVERS.items():
            params = StdioServerParameters(command=sys.executable, args=[str(path)])
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            STATE["sessions"][name] = session
            for t in (await session.list_tools()).tools:
                if t.name != "verify":
                    STATE["route"][t.name] = name
                    STATE["tools"].append(_as_ollama_tool(t))
        print(
            f"Pipeline Discovery Lab: http://{HOST}:{PORT}  (model {MODEL}{', through the Claude API' if PROVIDER == 'claude' else ''}; "
            + "; ".join(f"{k}: {sum(1 for v in STATE['route'].values() if v == k)} tools" for k in STATE["sessions"])
            + ")",
            flush=True,
        )
        yield


app = Starlette(
    routes=[
        Route("/", page),
        Route("/api/status", status),
        Route("/api/layers/{name}.geojson", layer),
        Route("/api/ask", ask_route, methods=["POST"]),
        Route("/api/brief", brief_route, methods=["POST"]),
    ],
    lifespan=lifespan,
)

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
