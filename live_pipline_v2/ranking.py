"""Bounded event-aware ranking. Scores are ordering signals, not probabilities."""
from collections import Counter
from dataclasses import replace
from math import sqrt
import re

from .controls import Controls
from .events import conflict, recurring

DEADLINE = re.compile(r"\b(?:ends?|deadline|closes?|last (?:date|day))\b")


def duplicate(left, right):
    if left["headline"] == right["headline"]:
        return True
    a, b = set(left["headline"].split()), set(right["headline"].split())
    return len(a) >= 7 and len(a & b) >= 0.90 * len(a | b)


def lasting_evidence(days, cosine, terms, combined, names):
    """Long gaps need corroboration. Keep slow developments and explainers."""
    if days <= 30:
        return True
    if days <= 90:
        return ((cosine >= .82 and combined >= 4)
                or (cosine >= .78 and bool(names))
                or (cosine >= .75 and len(terms) >= 2))
    return combined >= 3 and (bool(names) or cosine >= .88 or combined >= 5)


def score(source, candidate, controls=Controls()):
    a, b = source["evidence"], candidate["evidence"]
    if conflict(a, b):
        return None, "conflict"
    if duplicate(a, b) or (source["url"] and source["url"] == candidate["url"]):
        return None, "duplicate"

    sa, sb = set(a["terms"]), set(b["terms"])
    terms = sa & sb
    support = ((sa | set(a["lead"])) & (sb | set(b["lead"]))) - terms
    names = set(a["names"]) & set(b["names"])
    groups = set(a["groups"]) & set(b["groups"])
    linked = candidate["id"] in a["links"] or source["id"] in b["links"]
    if not controls.entities:
        names.clear()
    if not controls.events:
        groups.clear()
    if not controls.links:
        linked = False
    cosine = max(0., min(1., candidate["cosine"]))
    days = abs((source["published"] - candidate["published"]).total_seconds()) / 86400
    # Recurring deadline notices can look nearly identical after an extension.
    if ("exam" in a["facts"] and "exam" in b["facts"] and days > 2
            and DEADLINE.search(a["headline"]) and DEADLINE.search(b["headline"])):
        return None, "repeated_deadline"
    if not linked and recurring(a, b, days):
        return None, "recurring_bulletin"

    overlap = len(terms) / sqrt(max(1, len(sa) * len(sb)))
    combined = len(terms) + len(support)
    context = combined / sqrt(max(1, (len(sa) + len(a["lead"])) * (len(sb) + len(b["lead"]))))
    # A breaking story can move from the headline into the summary as it develops.
    # Use a short window unless independent evidence supports a lasting connection.
    timely = (days <= 5 and cosine >= .80 and combined >= 2) or (
        days <= 1 and ((cosine >= .82 and combined) or (cosine >= .76 and combined >= 3)))
    specific = len(terms) >= 2 and (
        (days <= 10 and cosine >= .68 and combined >= 3 and overlap >= .25) or
        (days <= 60 and cosine >= .75 and overlap >= .30))
    corroborated = ((groups and terms and cosine >= .58) or
                    (cosine >= .80 and terms and days <= 30) or
                    (len(terms) >= 2 and cosine >= .72 and (support or names or cosine >= .80)) or
                    (cosine >= .78 and (terms or names) and (len(support) >= 2 or (terms and names))) or
                    (cosine >= .86 and len(support) >= 3))
    if not (linked or timely or specific or corroborated):
        return None, "weak_evidence"
    if not (linked or groups or lasting_evidence(days, cosine, terms, combined, names)):
        return None, "stale_evidence"

    half_life = 3 if sa & {"weather", "rain", "forecast", "market"} else 21
    if "case" in a["facts"]:
        half_life = 120
    freshness = 2 ** (-days / half_life)
    parts = {
        "similarity": .60 * cosine, "headline": .10 * overlap,
        "context": .20 * context if controls.context else 0,
        "entities": .02 * min(2, len(names)), "event": .06 * bool(groups),
        "link": .14 * linked, "freshness": .10 * freshness if controls.freshness else 0,
    }
    shared = set(source.get("clusters", ())).intersection(candidate.get("clusters", ()))
    reasons = {
        "cosine": round(cosine, 4), "common_terms": sorted(terms)[:5],
        "support_terms": sorted(support)[:5], "entities": sorted(names), "event_keys": sorted(groups),
        "editorial_link": linked, "days_apart": round(days, 2),
    }
    if controls.clusters and shared:
        event = any(":e:" in key for key in shared)
        parts["cluster"] = .055 if event else .015
        reasons["cluster"] = "event" if event else "narrative"
    reasons["weights"] = {k: round(v, 8) for k, v in parts.items() if v}
    return (round(sum(parts.values()), 6), reasons), None


def diversify(remaining, previous):
    """D only. Discount repeated coverage while preserving editorial links."""
    events = {key for key in previous.get("clusters", ()) if ":e:" in key}
    if not events:
        return
    terms = set(previous["evidence"]["terms"] + previous["evidence"]["lead"])
    for i, (value, reasons, item) in enumerate(remaining):
        if reasons["editorial_link"] or events.isdisjoint(item.get("clusters", ())):
            continue
        other = set(item["evidence"]["terms"] + item["evidence"]["lead"])
        penalty = round(.08 * len(terms & other) / max(1, len(terms | other)), 6)
        old = reasons.get("redundancy_penalty", 0)
        if penalty > old:
            reasons["redundancy_penalty"] = penalty
            remaining[i] = (round(value + old - penalty, 6), reasons, item)


def rank(source, candidates, top_k, *, allow_diversity=True, controls=Controls(), prefer_recent=False):
    accepted = []
    rejected = Counter()
    # Studio measures freshness against eligible coverage after the relevance
    # checks. Generic V2 keeps its original distance-to-source score.
    use_recency = prefer_recent and controls.freshness
    base_controls = replace(controls, freshness=False) if use_recency else controls
    for item in candidates:
        scored, reason = score(source, item, base_controls)
        if reason:
            rejected[reason] += 1
        else:
            accepted.append((*scored, item))

    if use_recency and accepted:
        newest = max(item["published"] for _, _, item in accepted)
        for i, (value, reasons, item) in enumerate(accepted):
            # An archive can end years ago. Keep the same ordering as time passes.
            age = (newest - item["published"]).total_seconds() / 86400
            bonus = round(.01 * 2 ** (-age / 365), 8)
            reasons["freshness_age_days"] = round(age, 2)
            if bonus:
                reasons["weights"]["freshness"] = bonus
                accepted[i] = (round(value + bonus, 6), reasons, item)

    def order(row):
        return -row[0], -row[2]["published"].timestamp(), row[2]["id"]

    diversity = controls.clusters and allow_diversity and any(
        key.startswith("~v1:d:") for key in source.get("clusters", ()))
    accepted.sort(key=order, reverse=True)
    results, chosen = [], []
    while accepted:
        value, reasons, item = accepted.pop()
        if any(duplicate(item["evidence"], prev["evidence"])
               or (item["url"] and item["url"] == prev["url"]) for prev in chosen):
            rejected["duplicate"] += 1
            continue
        chosen.append(item)
        results.append({**{k: item[k] for k in ("id", "title", "section", "url")},
                        "published": item["published"].isoformat(),
                        "image": item["evidence"].get("image", ""), "score": value, "reasons": reasons})
        if len(results) == top_k:
            break
        if diversity and "cluster" in reasons:
            diversify(accepted, item)
            accepted.sort(key=order, reverse=True)
    return results, dict(rejected)
