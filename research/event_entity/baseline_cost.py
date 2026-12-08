import json
import sys
import time
from pathlib import Path

import psutil

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
start=time.perf_counter()
from src.story_signals import extract_story_signals
load_seconds=time.perf_counter()-start
work=root/"scratch/entity_run"
rows=json.loads((work/"articles.json").read_text(encoding="utf8"))
keys=json.loads((work/"sample.json").read_text())
start=time.perf_counter()
results=[extract_story_signals(rows[k]["title"],rows[k]["description"]) for k in keys]
elapsed=time.perf_counter()-start
stats=dict(n=len(keys),load_s=load_seconds,seconds=elapsed,peak_rss=psutil.Process().memory_info().peak_wset,
           json_bytes=sum(len(json.dumps(r,ensure_ascii=False,separators=(",",":")).encode()) for r in results))
(work/"baseline_stats.json").write_text(json.dumps(stats))
