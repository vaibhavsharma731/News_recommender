"""Compare ranking choices on fixed lists. This module never writes to a service."""
import argparse
from collections import Counter
from math import log1p, sqrt
from statistics import mean

import numpy as np

from live_pipline_v2 import ranking
from .evaluate_v2_archive import dataset, dcg
from .v2_models import LAB


class BM25:
    """Title-weighted, source-normalised BM25 on the training documents."""

    def __init__(self, lists):
        docs = {row["id"]: row["evidence"] for src, pool, _ in lists for row in [src, *pool]}
        self.n = len(docs)
        self.df = Counter(w for f in docs.values() for w in set(f["terms"] + f["lead"]))
        self.avg = mean(2*len(f["terms"]) + len(f["lead"]) for f in docs.values())

    def score(self, a, b):
        def relevance(row):
            terms, lead = set(row["terms"]), set(row["lead"])
            norm = 1.2 * (.25 + .75 * (2*len(terms) + len(lead)) / self.avg)
            total = 0
            for w in query & (terms | lead):
                tf = 2*(w in terms) + (w in lead)
                idf = log1p((self.n - self.df[w] + .5) / (self.df[w] + .5))
                total += idf * (2 if w in title else 1) * tf * 2.2 / (tf + norm)
            return total

        title = set(a["terms"])
        query = title | set(a["lead"])
        return relevance(b) / max(.001, relevance(a))


def features(src, item, bm25):
    a, b = src["evidence"], item["evidence"]
    u, v = set(a["terms"]), set(b["terms"])
    su, sv = u | set(a["lead"]), v | set(b["lead"])
    n, m = set(a["names"]), set(b["names"])
    days = abs((src["published"]-item["published"]).total_seconds()) / 86400
    shared = bool(set(a["groups"]) & set(b["groups"]))
    same = bool(src["section"] and src["section"] == item["section"])

    def overlap(x, y):
        return len(x & y) / sqrt(max(len(x)*len(y), 1))

    def fraction(x, y):
        return len(x & y) / max(len(x), 1)

    return [item["cosine"], bm25.score(a, b), overlap(su, sv), overlap(u, v),
            len(su & sv), len(u & v), overlap(n, m), len(n & m), shared, log1p(days),
            same, ranking.conflict(a, b), fraction(u, sv), fraction(v, su), fraction(n, m), fraction(m, n)]


def fit(training, bm25):
    from xgboost import XGBRanker

    x, y, q = [], [], []
    for i, (src, pool, group) in enumerate(sorted(training, key=lambda g: g[0]["id"])):
        for row, label in zip(pool, group, strict=True):
            x.append(features(src, row, bm25))
            y.append(label["gain"])
            q.append(i)
    model = XGBRanker(n_estimators=45, max_depth=3, learning_rate=.08, n_jobs=2, random_state=22,
                      objective="rank:ndcg", ndcg_exp_gain=False)
    return model.fit(np.array(x), np.array(y), qid=np.array(q))


def diversify(pool, scores):
    # Greedy maximum marginal relevance using title token Jaccard.
    terms = [set(row["evidence"]["terms"]) for row in pool]
    ordered = []
    remaining = list(range(len(pool)))
    while remaining:
        def utility(i):
            redundancy = max((len(terms[i] & terms[j]) / max(1, len(terms[i] | terms[j]))
                              for j in ordered), default=0)
            return scores[i] - .15*redundancy
        best = max(remaining, key=utility)
        remaining.remove(best)
        ordered.append(best)
    return [-ordered.index(i) for i in range(len(pool))]


def compare(lists, bm25, model, alternatives):
    metrics = {}
    for src, pool, group in lists:
        gains = {p["candidate_id"]: p["gain"] for p in group}
        ideal = dcg(sorted(gains.values(), reverse=True))
        x = np.array([features(src, c, bm25) for c in pool])
        raw = [ranking.score(src, c)[0] for c in pool]
        scores = np.array([v[0] if v else -10. for v in raw])
        dense, lexical = x[:, 0], x[:, 1]
        trials = {"archive dense": dense, "BM25": lexical, "70/30": .7*dense + .3*lexical,
                  "LambdaMART": model.predict(x), "V2": scores,
                  "MMR": diversify(pool, scores)}
        for name, vectors in alternatives.items():
            trials[name] = [float(vectors[src["id"]] @ vectors[c["id"]]) for c in pool]

        for name, values in trials.items():
            for gated in [False, True]:
                if name in ("V2", "MMR") and not gated:
                    continue
                tag = name + (" + V2 gates" if gated and name != "V2" else "")
                stat = metrics.setdefault(tag, dict(ndcg=[], labels=Counter(), empty=0))
                chosen = []
                for i in sorted(range(len(pool)), key=lambda i: (-values[i], -pool[i]["published"].timestamp(),
                                                                  pool[i]["id"])):
                    if gated:
                        if not raw[i] or any(ranking.duplicate(pool[i]["evidence"], p["evidence"])
                                             for p in chosen):
                            continue
                    chosen.append(pool[i])
                    if len(chosen) == 5:
                        break
                returned = [gains[p["id"]] for p in chosen]
                stat["labels"].update(returned)
                stat["empty"] += not returned
                if ideal:
                    stat["ndcg"].append(dcg(returned)/ideal)

    for name, s in metrics.items():
        print(name, round(mean(s["ndcg"]), 4), *(s["labels"][k] for k in (7, 3, 0)), s["empty"])


def main(path):
    splits = {"train": [], "val": [], "test": []}
    for src, pool, group in dataset(path, consolidated=True):
        split, = {r["split"] for r in group}
        splits[split].append((src, pool, group))
    bm25 = BM25(splits["train"])
    model = fit(splits["train"], bm25)
    alternatives = {}
    for name in ("bge", "mini", "harvard"):
        p = LAB / (name + "_fixed.npz")
        if p.exists():
            with np.load(p, allow_pickle=False) as f:
                alternatives[name] = dict(zip(f["id"], f["vec"], strict=True))
    for split in ("val", "test"):
        print(split, len(splits[split]), "nDCG@5 direct background zero-gain empty")
        compare(splits[split], bm25, model, alternatives)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    main(parser.parse_args().archive)
