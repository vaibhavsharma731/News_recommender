"""Compare Live article ranking variants against partial judgments in a read-only snapshot.

Run as a standalone process with python -m research.event_entity.evaluate_live.
"""
import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from sqlalchemy import text

import config
from api.recommendations.contracts import RecommendRequest
from api.recommendations.live_story import compute_live_article_recommendations
from db.connection import SessionLocal, reset_search_path, set_search_path
from db.dataset_repository import DatasetRepository
from db.repository import ArticleRepository


DIRECT = {"same_event", "development"}
OTHER = {"different_location", "repeated_or_parallel_event", "same_person_unrelated",
         "same_subject_different_event", "unrelated"}


def judgments(path):
    labels = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source, candidate, label = (row[k].strip() for k in ("source", "candidate", "relationship"))
            if not source or not candidate or source == candidate or candidate in labels[source]:
                raise ValueError(f"Invalid or duplicate pair {source} / {candidate}")
            if label not in DIRECT | OTHER | {"related_background", "uncertain"}:
                raise ValueError(f"Unknown relationship {label}")
            labels[source][candidate] = label
    if not labels:
        raise ValueError("No judgments")
    return labels


def summarize(runs):
    totals, statuses = Counter(), Counter()
    reciprocal_ranks, latency = [], []
    for labels, payload, ms in runs:
        diag = payload["retrieval_diagnostics"]
        direct = {aid for aid, label in labels.items() if label in DIRECT}
        ranked = [str(rec["article"]["id"]) for rec in payload["recommendations"][:5]]
        totals["direct_pairs"] += len(direct)
        totals["retrieved_direct"] += len(direct.intersection(diag["candidate_ids"]))
        totals["eligible_direct"] += len(direct.intersection(diag["eligible_ids"]))
        totals["top5_direct"] += len(direct.intersection(ranked))
        totals["top5_background"] += sum(labels.get(i) == "related_background" for i in ranked)
        totals["top5_other_events"] += sum(labels.get(i) in OTHER - {"unrelated"} for i in ranked)
        totals["top5_unrelated"] += sum(labels.get(i) == "unrelated" for i in ranked)
        totals["top5_unjudged"] += sum(labels.get(i, "uncertain") == "uncertain" for i in ranked)
        totals["empty"] += int(not ranked)
        if direct:
            reciprocal_ranks.append(next((1/r for r, i in enumerate(ranked, 1) if i in direct), 0))
        statuses[payload["entity_diagnostics"]["status"]] += 1
        latency.append(ms)
    return dict(totals, sources=len(runs), sources_with_direct=len(reciprocal_ranks),
                direct_mrr_at_5=round(mean(reciprocal_ranks), 4) if reciprocal_ranks else None,
                entity_status=dict(statuses), median_ms=round(median(latency), 2),
                p95_ms=round(sorted(latency)[math.ceil(len(latency)*0.95)-1], 2))


def evaluate(dataset, labels, as_of, include_bm25=False):
    """Do not call from the server. This standalone experiment varies process configuration."""
    variants = [(False, False), (False, True)]
    if include_bm25:
        variants += [(True, False), (True, True)]
    runs = defaultdict(list)
    try:
        with SessionLocal() as db:
            db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
            identity = DatasetRepository.get_dataset_identity(db, dataset)
            if not identity or identity["pipeline_type"] != "live":
                raise ValueError("Specify a registered Live dataset")
            set_search_path(db, identity["schema_name"])
            ids = set(labels).union(*labels.values())
            present = set(db.scalars(text("SELECT id FROM articles WHERE id = ANY(:ids)"),
                                     {"ids": sorted(ids)}))
            if ids != present:
                raise ValueError(f"Dataset missing {len(ids - present)} judged article IDs")
            for pos, (source_id, pairs) in enumerate(sorted(labels.items())):
                source = ArticleRepository.get_article(db, source_id)
                offset = pos % len(variants)  # rotate first run to distribute cache warming
                for bm25, entities in variants[offset:] + variants[:offset]:
                    name = ("bm25" if bm25 else "postgres") + ("+entities" if entities else "")
                    request = RecommendRequest(article_id=source_id, dataset=dataset, method="hybrid",
                                               top_k=5, as_of=as_of, use_entity_ranking=entities,
                                               use_experimental_ranker=False)
                    with patch.object(config, "BUILD_LIVE_BM25", bm25):
                        start = time.perf_counter()
                        result = compute_live_article_recommendations(
                            db, request, source, start, database_cache="evaluation")
                        duration = (time.perf_counter() - start) * 1000
                    status = result["retrieval_diagnostics"]["bm25_status"]
                    if bm25 and status != "active":
                        raise ValueError(f"BM25 unavailable for {source_id} ({status})")
                    runs[name].append((pairs, result, duration))
    finally:
        reset_search_path()
    return {name: summarize(items) for name, items in runs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pairs", type=Path, default=Path(__file__).with_name("pair_reference.csv"))
    parser.add_argument("--as-of", type=datetime.fromisoformat, default=datetime.now(timezone.utc))
    parser.add_argument("--bm25", action="store_true", help="Requires previously built Live BM25 tables")
    args = parser.parse_args()
    if args.as_of.tzinfo is None:
        parser.error("Include a UTC offset in --as-of")
    results = evaluate(args.dataset, judgments(args.pairs), args.as_of, args.bm25)
    print(json.dumps({"as_of": args.as_of.isoformat(), "results": results}, indent=2))


if __name__ == "__main__":
    main()
