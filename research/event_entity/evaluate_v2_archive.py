"""Offline ranking diagnostic on fixed, AI-labeled Level 2 lists. No model loading."""
import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from statistics import mean
from zipfile import ZipFile

import numpy as np

from live_pipline_v2.evidence import features
from live_pipline_v2.ranking import rank
from live_pipline_v2.storage import timestamp


def table(archive, name):
    return csv.DictReader(io.StringIO(archive.read(name + ".csv").decode("utf-8-sig")))


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:5]))


def dataset(path, *, consolidated=False, corpus=None):
    with ZipFile(path) as outer:
        with ZipFile(io.BytesIO(outer.read("level2_ranking_v3_results.zip"))) as results:
            labels = list(table(results, "consolidated_labels" if consolidated
                                else "previous_test_diagnostic_predictions"))
        with ZipFile(io.BytesIO(outer.read("level2_preparation.zip"))) as prep:
            pairs = {r["pair_id"]: r for r in table(prep, "blind_pair_review")}
            with prep.open("article_signals.jsonl") as source:
                signals = {str(s["article_id"]): s["entities"] for s in map(json.loads, source)}
            with np.load(io.BytesIO(prep.read("article_embeddings.npz")), allow_pickle=False) as data:
                vectors = dict(zip(data["article_id"], data["embedding"], strict=True))

    def article(pair, side):
        record = pairs[pair["pair_id"]]
        key = record[side + "_id"]
        if key != pair[side + "_id"]:
            raise ValueError("Archive ID mismatch")
        title = record[side + "_title"]
        names = [{"label": n["label"], "surface": n["text"]} for n in signals[key]]
        description = record[side + "_description"]
        return dict(id=key, title=title, section=record[side + "_section"], url="",
                    published=timestamp(record[side + "_date"]), entities=names,
                    description=description, evidence=features(title, description, names))

    if corpus is not None:
        # Cluster all reviewed articles, including those without a final judgment.
        for pair in pairs.values():
            for side in ("source", "candidate"):
                key = pair[side + "_id"]
                if key not in corpus:
                    corpus[key] = dict(article(pair, side), embedding=vectors[key])

    groups = defaultdict(list)
    gains = {"same_event": 7, "follow_up": 7, "useful_background": 3}
    for row in labels:
        if consolidated:
            if row["pair_id"] not in pairs:
                continue
            row["split"] = pairs[row["pair_id"]]["split"]
            row["gain"] = gains.get(row["relationship_label"], 0)
        groups[row["source_id"]].append(row)
    for source_id, group in groups.items():
        src = article(group[0], "source")
        pool = []
        for pair in group:
            candidate = article(pair, "candidate")
            x, y = vectors[source_id], vectors[candidate["id"]]
            candidate["cosine"] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
            pool.append(candidate)
        yield src, pool, group


def evaluate(path):
    metrics = defaultdict(list)
    labels = Counter()
    groups = 0
    for src, pool, group in dataset(path):
        groups += 1
        recommendations, _ = rank(src, pool, 5)
        lookup = {p["candidate_id"]: p for p in group}
        ordered = [lookup[item["id"]] for item in recommendations]
        labels.update(item["relationship_label"] for item in ordered)
        ideal = dcg(sorted((float(p["gain"]) for p in group), reverse=True))
        if ideal:
            metrics["v2"].append(dcg([float(p["gain"]) for p in ordered]) / ideal)
            for key in ("hybrid", "selected"):
                baseline = sorted(group, key=lambda p: -float(p[key]))
                metrics[key].append(dcg([float(p["gain"]) for p in baseline]) / ideal)
    return {"groups": groups, "positive_groups": len(metrics["v2"]),
            "ndcg_at_5": {k: round(mean(v), 4) for k, v in metrics.items() if v},
            "v2_returned_labels": dict(labels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    print(json.dumps(evaluate(parser.parse_args().archive), indent=2))
