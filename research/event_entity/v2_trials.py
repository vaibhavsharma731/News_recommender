"""Offline ablations. Run after v2_models.py from the repository root."""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from live_pipline_v2 import evidence, ranking, storage
from live_pipline_v2.evaluation import DIRECT
from .v2_models import LAB, HERE, INPUT, read

FAMILY = {"political party": "organization", "company": "organization",
          "sports team": "organization", "tournament": "event"}
THRESHOLDS = (.35, .5, .6, .7, .8, .9)


def entity_metrics(predictions, cutoff=.5):
    totals = Counter()
    for key, example in read(HERE / "headline_reference.json").items():
        gold = {(i, j, FAMILY.get(t, t)) for i, j, t, *_ in example["entities"]}
        seen, predicted = set(), set()
        for i, j, label, surface, *score in predictions[key]["entities"]:
            if score and score[0] < cutoff:
                continue
            key_text = " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", surface).casefold()))
            if key_text not in seen:
                predicted.add((i, j, FAMILY.get(label, label)))
                seen.add(key_text)
        exact = len({r[:2] for r in gold} & {r[:2] for r in predicted})
        totals.update(gold=len(gold), predicted=len(predicted), exact=exact,
                      typed=len(gold & predicted))
    denom = totals["gold"] + totals["predicted"]
    return dict(**totals, f1=round(2*totals["exact"]/denom, 4),
                typed_f1=round(2*totals["typed"]/denom, 4))


def encoder(name, ids):
    with np.load(LAB / (name + ".npz"), allow_pickle=False) as data:
        if list(data["id"]) != list(ids):
            raise ValueError("Mismatched corpus order")
        vectors = data["vec"]
        return vectors @ vectors.T


def entities(name, cutoff=.5):
    if name == "none":
        return {}
    path = LAB / (name + "_lead.json")
    if name == "gliner" and not path.exists():
        predictions = read(INPUT / "gliner_lead.json") | read(INPUT / "gliner_candidate.json")
    else:
        predictions = read(path)
    if cutoff != .5 and any(len(e) < 5 for r in predictions.values() for e in r["entities"]):
        raise ValueError(f"Re-run v2_models {name} with --leads-only to record confidence")
    return {k: [dict(label=label, surface=surface)
                for _, _, label, surface, *score in row["entities"]
                if not score or score[0] >= cutoff] for k, row in predictions.items()}


def worker_snapshot(path):
    """Read the small frozen replay only. Reject missing IDs or bad vectors."""
    with path.open(encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != set(read(INPUT / "articles.json")):
        raise ValueError("Mismatched worker corpus")
    vectors = [r["embedding"] for r in rows]
    matrix = np.asarray([np.fromstring(v.strip("[]"), sep=" ") if isinstance(v, str) else v
                         for v in vectors], dtype=float)
    if matrix.shape != (len(rows), 384) or not np.isfinite(matrix).all():
        raise ValueError("Invalid worker embeddings")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero worker vector")
    matrix /= norms
    return by_id, matrix @ matrix.T


def shortlist(source, pool, dense):
    # Use exact dense neighbors in the tiny sample, then bounded posting matches.
    hits = {c["id"] for c in pool[:40]}
    if dense:
        return pool[:40]
    t = source["published"]
    for key in source["keys"]:
        same = [c for c in pool if key in c["keys"]]
        earlier = [c for c in same if c["published"] <= t]
        later = [c for c in same if c["published"] > t]
        order = lambda c: (c["published"], c["id"])
        hits.update(c["id"] for c in sorted(earlier, key=order, reverse=True)[:5])
        hits.update(c["id"] for c in sorted(later, key=order)[:4])
    return [c for c in pool if c["id"] in hits]


def replay(name, extractor=None, *, snapshot=None, cutoff=.5):
    labels = defaultdict(dict)
    with (HERE / "pair_reference.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            labels[row["source"]][row["candidate"]] = row["relationship"]
    if snapshot is None:
        articles = read(INPUT / "articles.json")
        sim = encoder(name, articles)
    else:
        articles, sim = snapshot
    if extractor == "worker":
        names = {k: [e for e in r["entities"] if e["score"] >= cutoff]
                 for k, r in articles.items()}
    else:
        names = entities(extractor, cutoff) if extractor else {}
    if extractor and extractor != "none" and set(names) != set(articles):
        raise ValueError("Incomplete extraction")
    rows = []
    for key, record in articles.items():
        data = evidence.features(record["title"], record["description"], names.get(key))
        rows.append(dict(id=key, title=record["title"], published=storage.timestamp(record["date"]),
                         url="", section=record["section"], evidence=data,
                         keys=set(evidence.posting_keys(data))))
    counts, reciprocal = Counter(), []
    retrieved = empty = 0
    for i, src in enumerate(rows):
        if src["id"] not in labels:
            continue
        pairs = labels[src["id"]]
        direct = {k for k, label in pairs.items() if label in DIRECT}
        pool = [dict(rows[j], cosine=float(sim[i, j])) for j in np.argsort(-sim[i]) if j != i]
        subset = shortlist(src, pool, extractor is None)
        retrieved += len(direct.intersection(c["id"] for c in subset))
        out = ranking.rank(src, subset, 5)[0] if extractor else subset[:5]
        empty += not out
        counts.update(pairs.get(c["id"], "unjudged") for c in out)
        if direct:
            reciprocal.append(next((1/r for r, c in enumerate(out, 1) if c["id"] in direct), 0.))
    return dict(retrieved=retrieved, direct=sum(counts[k] for k in DIRECT), empty=empty,
                mrr=round(mean(reciprocal), 4), labels=dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-rows", type=Path, help="Local publication rows in JSONL format")
    parser.add_argument("--tune", action="store_true", help="Replay at best headline cutoff")
    args = parser.parse_args()
    worker = worker_snapshot(args.worker_rows) if args.worker_rows else None
    for encoder_name in ["bge", "mini", "harvard"]:
        print(encoder_name, "dense only", replay(encoder_name))
    for n in ["none", "gliner", "small", "base", "multi"]:
        best = .5
        if n != "none":
            path = LAB / (n + "_headline.json")
            if n == "gliner" and not path.exists():
                path = INPUT / "gliner_headline.json"
            print(n, entity_metrics(read(path)))
            sweep = LAB / (n + "_sweep.json")
            if sweep.exists():
                raw = read(sweep)
                scores = {t: entity_metrics(raw, t)["typed_f1"] for t in THRESHOLDS}
                print(n, "thresholds", scores)
                # Lead files contain only predictions at or above 0.50.
                best = max((t for t in THRESHOLDS if t >= .5), key=scores.get)
        for t in sorted({.5, best} if args.tune else {.5}):
            print("lead vectors", n, t, replay("bge", n, cutoff=t))
            if worker:
                print("worker vectors", n, t, replay("bge", n, snapshot=worker, cutoff=t))
    if worker:
        for t in THRESHOLDS[1:] if args.tune else [.5]:
            print("original worker", t, replay("bge", "worker", snapshot=worker, cutoff=t))
