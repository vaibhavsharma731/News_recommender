"""End-to-end live HTTP benchmark with honest concurrency throughput/percentiles."""
import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:5000/api/recommend")
parser.add_argument("--dataset", required=True)
parser.add_argument("--article-id", required=True)
parser.add_argument("--requests", type=int, default=100)
parser.add_argument("--concurrency", type=int, default=8)
parser.add_argument("--fresh", action="store_true", help="Run retrieval for every request, bypassing the recommendation cache")
args = parser.parse_args()
body = json.dumps({"dataset": args.dataset, "article_id": args.article_id,
                   "method": "hybrid", "top_k": 5, "fresh_live_run": args.fresh}).encode()


def once(_):
    started = time.perf_counter()
    req = urllib.request.Request(args.url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as response:
        response.read()
    return (time.perf_counter() - started) * 1000


wall = time.perf_counter()
with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
    latencies = list(pool.map(once, range(args.requests)))
wall = time.perf_counter() - wall
ordered = sorted(latencies)


def pct(p):
    return ordered[min(len(ordered) - 1, int(round((len(ordered) - 1) * p)))]


print(json.dumps({
    "sample_count": len(latencies), "concurrency": args.concurrency, "fresh_live_run": args.fresh,
    "wall_seconds": round(wall, 3), "throughput_rps": round(len(latencies) / wall, 2),
    "p50_ms": round(pct(.50), 2), "p95_ms": round(pct(.95), 2),
    "p99_ms": round(pct(.99), 2), "mean_ms": round(statistics.mean(latencies), 2),
}, indent=2))
