# Recorded inputs of the team photo check (D50 d)

Two people looked at before and after aerial photos of 31 sites (known spills and suspects) in two booklets made by
`discovery/spill_check.py` and recorded what they saw. Those answers cannot be rebuilt by code, so they are kept here.

- `photo_check_answers.csv`: every answered row of the two answer workbooks (`Spill check - answers - Booklet B1.xlsx`
  and `B2.xlsx`, Nov 8, 2026), 31 rows: booklet, site, kind, date and the five answer columns. The reviewers'
  free-text `Notes` column is left out; no script reads it.
- `photo_check_sites.csv`: a copy of `Spill check - sites.csv` (Oct 12, 2026), the site list the booklets were made
  from (booklet, page, label, spill, satellite score, photo dates, land cover). It was written by the booklet build,
  which reads Earth Engine and NAIP.

`discovery/spill_check.py --score` and `publish/map_data.py` read the workbooks in
`outputs/checks/spill_check/` when they are there and these files otherwise. Checked Nov 28, 2026: both give the same
scores and the same map data spills layer.
