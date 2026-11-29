# Recorded inputs of the Oct 25 exploration

Two files in this exploration were gathered or typed by hand, so no code can rebuild them. They are kept here exactly
as recorded on Oct 25, 2026, so the scripts that use them run from this repository.

| File | What it is | Used by |
|---|---|---|
| `A_pipelines_inservice.csv` | 31 Texas pipelines built 2012-2024 with their in-service month, operator, product, size and route, a confidence grade, and the source links for each row | `a_rule1_dating.py` (does rule 1 date real pipelines?) |
| `A_sources_note.md` | How that lookup was built (web search summaries; confidence rules; corrections and dropped lines) | documentation |
| `E_observations.csv` | What an observer saw in each aerial photo of section E's paired segments (seven yes / some / no fields, a note, and a pattern per pair) | documentation of section E (FINDINGS: "a look, not a test"; one observer, not blind to which side was poor) |

The in-service dates come from press releases, SEC filings and trade press, as listed in each row; treat medium and
low confidence rows as approximate.
