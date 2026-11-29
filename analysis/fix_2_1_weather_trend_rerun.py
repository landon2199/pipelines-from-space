"""Fix 2.1 (Nov 7 fix plan): rerun weather_adjusted_trend.py on today's segment_spring.parquet (D50 rebuild, Oct 21)
without touching its Oct 12 outputs. The script itself is unchanged; this wrapper only points its output folder to
outputs/results/fixes_2026-11-07/2.1_weather_trend/ and refuses to run if every_pipeline_record.load() would rebuild
the cached table (it rebuilds and overwrites it when the cache is stale).
Usage: python fix_2_1_weather_trend_rerun.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import every_pipeline_record as epr  # noqa: E402
import weather_adjusted_trend as wat  # noqa: E402
from common.config import R  # noqa: E402

cache = epr.OUT / "segment_spring.parquet"
if not epr.fresh(cache):
    raise SystemExit(f"{cache} is not fresh under {epr.CACHE_RULE}; load() would rebuild it. Stopping.")
wat.OUT = R / "fixes_2026-11-07" / "2.1_weather_trend"
wat.main()
