"""Repeatable warm service benchmark. Includes pool checkout and transaction time."""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
from threading import local
from time import perf_counter
from urllib.parse import urlencode

import numpy as np

from .ingestion import cursor
from .retrieval import EF_SEARCH, SQL, params, recommend
from .storage import status


def queries(engine, count):
    with cursor(engine) as cur:
        # Sampling cost is deliberately outside the request measurements.
        cur.execute("""SELECT id FROM live_pipline_v2.articles WHERE published <= now()
                       ORDER BY md5(id) LIMIT %s""", (count,))
        ids = [r[0] for r in cur.fetchall()]
    if not ids:
        raise ValueError("No published articles")
    return [ids[i % len(ids)] for i in range(count)]


def diagnostics(engine, ids, *, studio=False):
    recalls = []
    with cursor(engine) as cur:
        info = status(cur)
        cur.execute(f"SET LOCAL hnsw.ef_search={EF_SEARCH}")
        cur.execute("EXPLAIN (ANALYZE,BUFFERS) " + SQL, params(ids[0], studio=studio))
        plan = [row[0].strip() for row in cur.fetchall()]
        # Compare the raw ANN branch against an exact scan before eligibility filters.
        for article_id in ids:
            sets = []
            for order in ("distance", "distance + 0"):
                cur.execute("""
                    WITH distances AS NOT MATERIALIZED (
                        SELECT id,embedding <=> (
                            SELECT embedding FROM live_pipline_v2.articles WHERE id=%s
                        ) AS distance FROM live_pipline_v2.articles
                    ) SELECT id FROM distances ORDER BY """ + order + " LIMIT 11", (article_id,))
                sets.append(set([r[0] for r in cur.fetchall() if r[0] != article_id][:10]))
            if sets[1]:
                recalls.append(len(sets[0] & sets[1]) / len(sets[1]))
    return {**info, "ann_queries": len(recalls),
            "ann_recall_at_10": round(float(np.mean(recalls)), 4) if recalls else None,
            "hnsw_used": any("v2_hnsw" in line for line in plan),
            "posting_index_used": any("postings_pkey" in line for line in plan),
            "sequential_scans": [line for line in plan if "Seq Scan" in line]}


def measure(engine, count=500, clients=1, exact_checks=10, loopback_port=None, *, studio=False):
    if count < 1 or not 1 <= clients <= 32 or not 0 <= exact_checks <= count:
        raise ValueError("Check request, client and exact-check counts")
    if loopback_port is not None and not 1 <= loopback_port <= 65535:
        raise ValueError("Invalid loopback port")
    ids = queries(engine, count)
    thread = local()

    def http_lookup(article_id):
        # Keep IDs on the machine. Never follow redirects or use an HTTP proxy.
        if not hasattr(thread, "client"):
            thread.client = HTTPConnection("127.0.0.1", loopback_port, timeout=3)
            cleanup.callback(thread.client.close)
        client = thread.client
        try:
            path = "/api/v2c/recommend?" if studio else "/api/live_pipline_v2/recommend?"
            client.request("GET", path + urlencode({"article_id": article_id}))
            response = client.getresponse()
            body = response.read()
            if response.status != 200:
                return None, f"HTTP {response.status}"
            data = json.loads(body)
            if data["article_id"] != article_id or not isinstance(data["results"], list):
                raise ValueError("Wrong V2 response")
            return data, None
        except Exception:
            client.close()
            raise

    def run(article_id):
        start = perf_counter()
        try:
            if loopback_port is not None:
                response, error = http_lookup(article_id)
                if error:
                    return ((perf_counter() - start) * 1000, 0, 0, error)
            else:
                with cursor(engine) as cur:
                    response = recommend(cur, article_id, studio=studio)
            return ((perf_counter() - start) * 1000, len(response["results"]),
                    response["considered"], None)
        except Exception as exc:
            return ((perf_counter() - start) * 1000, 0, 0, type(exc).__name__)

    with ExitStack() as cleanup, ThreadPoolExecutor(max_workers=clients) as pool:
        list(pool.map(run, ids[:min(30, count)]))
        start = perf_counter()
        rows = list(pool.map(run, ids))
        elapsed = perf_counter() - start
    times = [r[0] for r in rows]
    stats = np.percentile(times, [50, 95, 99])
    return {
        "requests": count, "clients": clients,
        "transport": "loopback_http" if loopback_port else "database",
        "max_ms": round(max(times), 2),
        "successful_within_500ms": sum(r[3] is None and r[0] <= 500 for r in rows),
        "p50_p95_p99_ms": stats.round(2).tolist(), "requests_per_second": round(count / elapsed, 2),
        "errors": dict(Counter(r[3] for r in rows if r[3])),
        "empty": sum(not r[1] and not r[3] for r in rows),
        "max_considered": max(r[2] for r in rows),
        **(diagnostics(engine, ids[:exact_checks], studio=studio) if exact_checks else {}),
    }
