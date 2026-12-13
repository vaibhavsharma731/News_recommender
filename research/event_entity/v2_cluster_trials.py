"""Compare offline groupings and live ranking on the same archive candidate lists."""
import argparse
import json
import os
import re
from itertools import batched
from collections import Counter, defaultdict

import numpy as np

from live_pipline_v2.clustering import assign, MODES
from live_pipline_v2.ranking import rank
from .evaluate_v2_archive import dataset, dcg


def paired(scores, baseline):
    difference = np.array(scores) - baseline
    rng = np.random.default_rng(41)
    samples = rng.choice(difference, (5000, len(scores))).mean(axis=1)
    return dict(improved=int((difference > 0).sum()), worse=int((difference < 0).sum()),
                delta=round(float(difference.mean()), 5),
                interval_95=np.percentile(samples, [2.5, 97.5]).round(5).tolist())


def trial(groups, memberships, *, diversity=True):
    totals, scores, events, narratives = Counter(), [], Counter(), Counter()
    for source, candidates, labels in groups:
        src = dict(source, clusters=memberships.get(source["id"], ()))
        pool = [dict(c, clusters=memberships.get(c["id"], ())) for c in candidates]
        gains = {r["candidate_id"]: r["gain"] for r in labels}
        totals["direct_available"] += sum(g == 7 for g in gains.values())
        for row in pool:
            shared = set(src["clusters"]).intersection(row["clusters"])
            if shared:
                target = events if any(":e:" in key for key in shared) else narratives
                target[gains[row["id"]]] += 1
        results, _ = rank(src, pool, 5, allow_diversity=diversity)
        ordered = [gains[r["id"]] for r in results]
        totals["direct"] += ordered.count(7)
        totals["background"] += ordered.count(3)
        totals["zero"] += ordered.count(0)
        totals["empty"] += not ordered
        ideal = dcg(sorted(gains.values(), reverse=True))
        if ideal:
            scores.append(dcg(ordered) / ideal)
    return dict(sources=len(groups), positive=len(scores), **totals,
                event_by_gain=dict(events), narrative_only_by_gain=dict(narratives),
                ndcg5=round(float(np.mean(scores)), 5) if scores else None), scores


def end_to_end(rows, splits):
    """Measure full retrieval against sparse labels in a disposable local database."""
    from db.connection import engine
    from live_pipline_v2.clustering import rebuild
    from live_pipline_v2.ingestion import cursor, writer
    from live_pipline_v2.retrieval import recommend
    from live_pipline_v2.storage import activate, init, publish

    name = os.environ.get("DB_TEST_NAME", "")
    if (engine is None or engine.url.host not in ("127.0.0.1", "localhost", "::1")
            or not re.fullmatch(r"newsrec_probe_[0-9a-f]{12}", name) or engine.url.database != name):
        raise ValueError("Requires an empty local probe matching DB_TEST_NAME")
    result = {}
    with writer(engine):
        with cursor(engine) as cur:
            cur.execute("SELECT current_database(),to_regnamespace('live_pipline_v2')")
            if cur.fetchone() != (name, None):
                raise ValueError("Existing V2 schema or database mismatch")
            init(cur, "archived-replay")
            for batch in batched(rows, 250):
                publish(cur, [dict(r, date=r["published"]) for r in batch], "archived-replay")
            activate(cur)
        for mode in ("a", *MODES):
            with cursor(engine) as cur:
                result[mode] = rebuild(cur, "off" if mode == "a" else mode)
            for name, groups in splits.items():
                counts = Counter()
                for source, _, labels in groups:
                    known = {r["candidate_id"]: r["gain"] for r in labels}
                    with cursor(engine) as cur:
                        response = recommend(cur, source["id"])
                    counts["empty"] += not response["results"]
                    for r in response["results"]:
                        counts[{7: "direct", 3: "background", 0: "zero",
                                None: "unjudged"}[known.get(r["id"])]] += 1
                result[mode][name] = dict(counts)
    return result


def compare(path, probe=False):
    corpus, splits = {}, defaultdict(list)
    for src, candidates, labels in dataset(path, consolidated=True, corpus=corpus):
        split, = {r["split"] for r in labels}
        splits[split].append((src, candidates, labels))
    rows = sorted(corpus.values(), key=lambda r: (r["published"], r["id"]))
    baseline, report = {}, {"articles": len(rows)}
    for mode in ("a", *MODES):
        memberships = {} if mode == "a" else assign(rows, mode)
        report[mode] = dict(grouped=sum(map(bool, memberships.values())))
        for name, groups in splits.items():
            metrics, scores = trial(groups, memberships)
            if mode == "a":
                baseline[name] = scores
            elif scores:
                metrics["vs_a"] = paired(scores, baseline[name])
            report[mode][name] = metrics
        if mode == "d":
            report["d_without_diversity"] = {}
            for name, groups in splits.items():
                metrics, _ = trial(groups, memberships, diversity=False)
                report["d_without_diversity"][name] = metrics
    if probe:
        report["retrieval"] = end_to_end(rows, splits)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--probe", action="store_true", help="Populate a fresh local test DB")
    args = parser.parse_args()
    print(json.dumps(compare(args.archive, args.probe), indent=2))
