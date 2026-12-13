"""Replay partial newsroom pair labels. Unjudged results remain unknown."""
import csv
from collections import Counter, defaultdict

from .ingestion import cursor
from .retrieval import recommend

DIRECT = {"same_event", "development"}


def evaluate(engine, path):
    labels = defaultdict(dict)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source, candidate = row["source"], row["candidate"]
            label = row["relationship"]
            if labels[source].setdefault(candidate, label) != label:
                raise ValueError("Conflicting pair judgments")
    counts = Counter()
    empty = total = hits = positive = 0
    reciprocal = 0.
    missing = []
    for source, pairs in labels.items():
        with cursor(engine) as cur:
            results = recommend(cur, source)["results"]
        ranked = [r["id"] for r in results]
        empty += not ranked
        counts.update(pairs.get(i, "unjudged") for i in ranked)
        direct = {k for k, v in pairs.items() if v in DIRECT}
        if direct:
            positive += 1
            total += len(direct)
            hits += len(direct.intersection(ranked))
            reciprocal += next((1 / i for i, k in enumerate(ranked, 1) if k in direct), 0.)
            missing.extend((source, k) for k in sorted(direct.difference(ranked)))
    return {"sources": len(labels), "positive_sources": positive, "direct_pairs": total,
            "direct_hits_at_5": hits, "missing": missing, "empty": empty,
            "direct_mrr_at_5": round(reciprocal / positive, 4) if positive else None,
            "returned_labels": dict(counts)}
