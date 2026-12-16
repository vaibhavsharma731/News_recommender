"""Optional chronological cluster index. Run under the V2 writer lock."""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from hashlib import blake2b
from itertools import batched

import numpy as np
from psycopg2.extras import execute_values

from .datasets import scoped

from . import VERSION
from .events import conflict, recurring

WINDOW = 2048
NEAREST = 12
MODES = ("b", "c", "d")


@dataclass(slots=True)
class Anchor:
    key: str
    published: datetime
    evidence: dict
    vector: np.ndarray


def group_key(article_id, mode, level):
    token = blake2b(article_id.encode(), digest_size=12).hexdigest()
    return f"~v1:{mode}:{level}:{token}"


def anchor(row, vector, mode, level):
    return Anchor(group_key(row["id"], mode, level), row["published"], row["evidence"], vector.copy())


def affinity(row, vector, root, level, *, evidence=None):
    """Require agreement with the original report to limit transitive drift."""
    days = (row["published"] - root.published).total_seconds() / 86400
    narrative = level == "n"
    if days > (90 if narrative else 21):
        return 0
    cosine = float(vector @ root.vector)
    if cosine < (.68 if narrative else .72):
        return 0
    a, b = row["evidence"], root.evidence
    if conflict(a, b) or recurring(a, b, days):
        return 0
    terms = set(a["terms"] + a["lead"]).intersection(b["terms"] + b["lead"])
    matched = set(a["names"]).intersection(b["names"])
    shared, names = len(terms), len(matched)
    explicit = not set(a["groups"]).isdisjoint(b["groups"])
    if shared < 2 or (shared < 4 and not (names or explicit)):
        return 0
    name_score, word_score = .02 * min(names, 2), .012 * min(shared, 6)
    key_score = .04 * explicit
    time_score = .05 * 2 ** (-days / (30 if narrative else 4))
    value = cosine + name_score + word_score + key_score + time_score
    threshold = .81 if narrative else .91
    if evidence is not None:
        evidence.update(terms=sorted(terms), entities=sorted(matched),
                        event_keys=sorted(set(a["groups"]).intersection(b["groups"])),
                        days_apart=round(days, 2), threshold=threshold, affinity=round(value, 6),
                        weights=dict(similarity=round(cosine, 6), entities=name_score,
                                     words=word_score, event=key_score, freshness=round(time_score, 6)))
    return value if value >= threshold else 0


def choose(row, vector, neighbors, mode):
    event = parent = None
    best_event = best_parent = 0
    seen = set()
    for root, story in neighbors:
        if root.key in seen:
            continue
        seen.add(root.key)
        if mode == "b":
            similarity = float(vector @ root.vector)
            value = similarity if similarity >= .82 else 0
        else:
            value = affinity(row, vector, root, "e")
        if value > best_event:
            best_event, event, parent = value, root, story
        if mode == "d" and not event and story.key not in seen:
            seen.add(story.key)
            value = affinity(row, vector, story, "n")
            if value > best_parent:
                best_parent, parent = value, story
    if event is None:
        event = anchor(row, vector, mode, "e")
    if mode == "d" and parent is None:
        parent = anchor(row, vector, mode, "n")
    return event, parent


def assign(rows, mode):
    """Consume unique rows ordered by (published, id). Only prior rows may vote."""
    if mode not in MODES:
        raise ValueError("Expected b, c or d")
    history = []
    previous = None
    counts = Counter()
    members = {}
    last = None
    for batch in batched(rows, 128):
        vectors = np.stack([r["embedding"] for r in batch]).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        block = vectors if previous is None else np.vstack((previous, vectors))
        similarities = vectors @ block.T
        for row, vector, scores in zip(batch, vectors, similarities, strict=True):
            order = row["published"], row["id"]
            if last is not None and order <= last:
                raise ValueError("Expected strict publication order")
            last = order
            end = len(history)
            start = max(0, end - WINDOW)
            prior = scores[start:end]
            # Stable ties by time and ID, including ties at the shortlist boundary.
            indices = np.flatnonzero(prior >= .65)
            nearest = indices[np.argsort(-prior[indices], kind="stable")[:NEAREST]]
            roots = choose(row, vector, (history[start + i] for i in nearest), mode)
            history.append(roots)
            keys = tuple(root.key for root in roots if root is not None)
            members[row["id"]] = keys
            counts[keys[0]] += 1
            # A parent adds no new candidates until two distinct events share it.
            if mode == "d" and counts[keys[0]] == 1:
                counts[keys[1]] += 1
        history = history[-WINDOW:]
        previous = block[-WINDOW:].copy()
    return {aid: tuple(key for key in keys if counts[key] > 1) for aid, keys in members.items()}


def articles(cur):
    with cur.connection.cursor(name="v2_cluster_input") as reader:
        reader.itersize = 512
        reader.execute(scoped(cur, """
            SELECT id,published,evidence,substring(vector_send(embedding) FROM 5)
            FROM live_pipline_v2.articles WHERE published <= now()
            ORDER BY published,id COLLATE "C"
        """))
        for aid, published, evidence, binary in reader:
            # pgvector sends two int16 fields before the network-order float32s.
            yield dict(id=aid, published=published, evidence=evidence,
                       embedding=np.frombuffer(binary, dtype=">f4"))


def rebuild(cur, mode):
    """Atomically reconcile cluster postings. Off leaves all original keys intact."""
    cur.execute("SELECT version FROM live_pipline_v2.state WHERE singleton")
    if cur.fetchone() != (VERSION,):
        raise ValueError("Incompatible V2 index")
    members = {} if mode == "off" else assign(articles(cur), mode)
    cur.execute("""CREATE TEMP TABLE v2_cluster_next (
        id varchar(100), key text, PRIMARY KEY(id,key)) ON COMMIT DROP""")
    pairs = ((aid, key) for aid, keys in members.items() for key in keys)
    for batch in batched(pairs, 2000):
        execute_values(cur, "INSERT INTO v2_cluster_next VALUES %s", batch, page_size=2000)
    cur.execute("ANALYZE v2_cluster_next")
    cur.execute("""DELETE FROM live_pipline_v2.postings p WHERE left(p.key,4)='~v1:'
                   AND NOT EXISTS (SELECT FROM v2_cluster_next n
                                   WHERE n.id=p.id AND n.key=p.key)""")
    deleted = cur.rowcount
    cur.execute("""INSERT INTO live_pipline_v2.postings (id,key,published)
                   SELECT n.id,n.key,a.published FROM v2_cluster_next n
                   JOIN live_pipline_v2.articles a ON a.id=n.id
                   ON CONFLICT DO NOTHING""")
    inserted = cur.rowcount
    cur.execute("DROP TABLE v2_cluster_next")
    levels = Counter(k.split(":")[2] for k in {k for keys in members.values() for k in keys})
    cur.execute("""UPDATE live_pipline_v2.state SET snapshot=jsonb_build_object(
                   'mode',%s::text,'articles',%s,'grouped',%s,'events',%s,
                   'built_at',clock_timestamp()) WHERE singleton""",
                (mode, len(members), sum(map(bool, members.values())), levels["e"]))
    return dict(mode=mode, scanned=len(members), grouped=sum(map(bool, members.values())),
                events=levels["e"], narratives=levels["n"], inserted=inserted, deleted=deleted)
