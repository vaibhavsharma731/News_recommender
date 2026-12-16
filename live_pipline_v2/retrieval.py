"""One statement and one MVCC snapshot per request. No model or corpus load."""
from dataclasses import asdict
from time import perf_counter

from . import VERSION
from .controls import Controls
from .ranking import rank
from .storage import READY

EF_SEARCH = 128
LIMITS = f"SET LOCAL hnsw.ef_search={EF_SEARCH}; SET LOCAL statement_timeout='350ms';"
ARCHIVE_LIMITS = f"SET LOCAL hnsw.ef_search={EF_SEARCH}; SET LOCAL statement_timeout='18s';"
MEMBERSHIPS = """ARRAY(SELECT p.key FROM live_pipline_v2.postings p
                       WHERE p.id=a.id AND left(p.key,4)='~v1:'
                       AND (NOT %(studio)s OR left(p.key,8)='~v1:c:e:') ORDER BY p.key LIMIT 2)"""
SQL = f"""
WITH gate AS MATERIALIZED (
    SELECT ok AND (NOT %(studio)s OR EXISTS (
        SELECT FROM live_pipline_v2.state st
        WHERE to_jsonb(st)->'snapshot'->>'mode'='c' AND recipe=%(recipe)s
    )) AS ok FROM ({READY}) availability
), src AS MATERIALIZED (
    SELECT a.*, CASE WHEN %(clusters)s THEN {MEMBERSHIPS}
                     ELSE ARRAY[]::text[] END AS clusters FROM live_pipline_v2.articles a
    WHERE a.id=%(id)s AND published <= COALESCE(%(asof)s::timestamptz, now())
    AND (SELECT ok FROM gate)
), neighbors AS MATERIALIZED (
    SELECT d.id FROM src s CROSS JOIN LATERAL (
        SELECT id FROM live_pipline_v2.articles
        ORDER BY embedding <=> s.embedding LIMIT 41
    ) d WHERE %(ann)s
), hits AS MATERIALIZED (
    SELECT h.id FROM src s CROSS JOIN LATERAL unnest(s.keys || s.clusters) k(term)
    CROSS JOIN LATERAL (
        (SELECT id FROM live_pipline_v2.postings
         WHERE key=k.term AND published <= s.published
         ORDER BY published DESC,id DESC LIMIT 5)
        UNION ALL
        (SELECT id FROM live_pipline_v2.postings
         WHERE key=k.term AND published > s.published
           AND published <= COALESCE(%(asof)s::timestamptz, now())
         ORDER BY published,id LIMIT 4)
    ) h
    WHERE CASE left(k.term,2)
        WHEN 'g:' THEN %(events)s WHEN 'n:' THEN %(entities)s
        WHEN '~v' THEN %(clusters)s ELSE %(keywords)s END
), pool AS MATERIALIZED (
    SELECT id FROM neighbors UNION SELECT id FROM hits
    UNION SELECT jsonb_array_elements_text(s.evidence->'links') FROM src s WHERE %(links)s
)
SELECT CASE WHEN g.ok THEN 'source' ELSE 'offline' END AS role,
       s.id,s.title,s.url,s.section,s.published,s.evidence,1::float8 AS cosine,s.clusters
FROM gate g LEFT JOIN src s ON true
UNION ALL
SELECT 'candidate',a.id,a.title,a.url,a.section,a.published,a.evidence,
       1 - (a.embedding <=> s.embedding),
       CASE WHEN cardinality(s.clusters)>0 THEN {MEMBERSHIPS} ELSE ARRAY[]::text[] END
FROM pool p JOIN live_pipline_v2.articles a ON a.id=p.id CROSS JOIN src s
WHERE a.id <> s.id AND a.published <= COALESCE(%(asof)s::timestamptz, now())
"""


class Unavailable(Exception):
    pass


def params(article_id, as_of=None, controls=Controls(), studio=False):
    from .ingestion import recipe
    return {"version": VERSION, "id": str(article_id), "asof": as_of,
            "studio": studio, "recipe": recipe() if studio else "", **asdict(controls)}


def recommend(cur, article_id, top_k=5, as_of=None, *, controls=Controls(), studio=False,
              archive_wait=False):
    if not 1 <= top_k <= 20:
        raise ValueError("Expected top_k between 1 and 20")
    start = perf_counter()
    limits = ARCHIVE_LIMITS if studio and archive_wait else LIMITS
    cur.execute(limits + SQL, params(article_id, as_of, controls, studio))
    columns = [d.name for d in cur.description]
    items = [dict(zip(columns, r)) for r in cur.fetchall()]
    source = next((item for item in items if item["role"] == "source"), None)
    if source is None:
        raise Unavailable("V2 index is not active")
    if source["id"] is None:
        raise LookupError("No published V2 article with this ID")
    candidates = [r for r in items if r["role"] == "candidate"]
    fetched = perf_counter()
    results, rejected = rank(source, candidates, top_k, controls=controls)
    end = perf_counter()
    return {
        "source": {**{k: source[k] for k in ("id", "title", "section", "url")},
                   "published": source["published"].isoformat(),
                   "image": source["evidence"].get("image", ""),
                   "entities": source["evidence"]["names"], "terms": source["evidence"]["terms"],
                   "event_keys": source["evidence"]["groups"], "clustered": bool(source["clusters"])},
        "controls": asdict(controls),
        "article_id": source["id"], "results": results, "considered": len(candidates),
        "rejected": rejected, "version": VERSION,
        "timing_ms": {"retrieve": round((fetched - start) * 1000, 3),
                      "rank": round((end - fetched) * 1000, 3),
                      "total": round((end - start) * 1000, 3)},
    }
