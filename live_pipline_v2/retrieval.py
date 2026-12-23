"""One statement and one MVCC snapshot per request. No model or corpus load."""
from collections import OrderedDict
from dataclasses import asdict
from threading import Lock
from time import perf_counter

from . import VERSION
from .controls import Controls
from .ranking import rank
from .storage import READY

EF_SEARCH = 128
ARCHIVE_EF_SEARCH = 64
HASH_ARCHIVE_EF_SEARCH = 24
LIMITS = f"SET LOCAL hnsw.ef_search={EF_SEARCH}; SET LOCAL statement_timeout='350ms';"
# PostgreSQL searches each child HNSW index independently before merging
# distances to find the global 41. Only use a smaller per-index breadth for
# the tested eight-way hash layout. Set it in the same round trip as retrieval.
ARCHIVE_LIMITS = f"""
SET LOCAL statement_timeout='18s';
SET LOCAL jit=off;
SELECT set_config('hnsw.ef_search', COALESCE(%(archive_ef)s, CASE WHEN EXISTS (
    SELECT FROM pg_partitioned_table p JOIN pg_attribute a
      ON a.attrelid=p.partrelid AND a.attnum=p.partattrs[0]
    WHERE p.partrelid='live_pipline_v2.articles'::regclass
      AND p.partstrat='h' AND p.partnatts=1 AND a.attname='id'
      AND (SELECT count(*) FROM pg_inherits WHERE inhparent=p.partrelid)=8
) THEN {HASH_ARCHIVE_EF_SEARCH} ELSE {ARCHIVE_EF_SEARCH} END)::text, true);
"""
PREVIEW_LIMITS = "SET LOCAL statement_timeout='4s';"
MEMBERSHIPS = """ARRAY(SELECT p.key FROM live_pipline_v2.postings p
                       WHERE p.id=a.id AND left(p.key,4)='~v1:'
                       AND (NOT %(studio)s OR left(p.key,8)='~v1:c:e:') ORDER BY p.key LIMIT 2)"""
# Retain only IDs. Publication, eligibility, evidence and scores are checked in
# the current request's database snapshot, including after another process publishes.
_neighbor_cache = OrderedDict()
_neighbor_lock = Lock()
NEIGHBOR_CACHE_SIZE = 512


def retrieval_sql(prepared="NULL::text[]", registry=""):
    return f"""
WITH gate AS MATERIALIZED (
    SELECT ok AND (NOT %(studio)s OR (
        to_jsonb(st)->'snapshot'->>'mode'='c' AND st.recipe=%(recipe)s
    )) AS ok, to_jsonb(st)->'snapshot'->>'built_at' AS generation
    FROM ({READY}) availability CROSS JOIN live_pipline_v2.state st WHERE st.singleton {registry} LIMIT 1
), src AS MATERIALIZED (
    SELECT a.*, g.generation, {prepared} AS prepared_ids,
           CASE WHEN %(clusters)s THEN {MEMBERSHIPS}
                     ELSE ARRAY[]::text[] END AS clusters FROM live_pipline_v2.articles a
    CROSS JOIN gate g
    WHERE a.id=%(id)s AND published <= COALESCE(%(asof)s::timestamptz, now()) AND g.ok
), neighbors AS MATERIALIZED (
    SELECT d.id FROM src s CROSS JOIN LATERAL (
        SELECT id FROM live_pipline_v2.articles
        ORDER BY embedding <=> s.embedding LIMIT 41
    ) d WHERE %(ann)s AND s.prepared_ids IS NULL
        AND (s.generation IS NULL OR s.generation IS DISTINCT FROM %(cached_generation)s)
    UNION ALL
    SELECT unnest(COALESCE(s.prepared_ids, %(cached_ids)s::text[])) FROM src s
    WHERE %(ann)s AND (s.prepared_ids IS NOT NULL OR s.generation = %(cached_generation)s)
), hits AS MATERIALIZED (
    SELECT h.id, CASE left(k.term,2)
        WHEN 'g:' THEN 'events' WHEN 'n:' THEN 'entities'
        WHEN '~v' THEN 'clusters' ELSE 'keywords' END AS channel
    FROM src s CROSS JOIN LATERAL unnest(s.keys || s.clusters) k(term)
    CROSS JOIN LATERAL (
        (SELECT id FROM live_pipline_v2.postings
         WHERE key=k.term AND published <= s.published
         ORDER BY published DESC,id DESC LIMIT 5)
        UNION ALL
        (SELECT id FROM live_pipline_v2.postings
         WHERE key=k.term AND published > s.published
           AND published <= COALESCE(%(asof)s::timestamptz, now())
         ORDER BY published,id LIMIT 4)
        UNION ALL
        -- Studio also checks recent updates beyond the first four follow-ups.
        (SELECT id FROM live_pipline_v2.postings
         WHERE %(studio)s AND key=k.term AND published > s.published
           AND published <= COALESCE(%(asof)s::timestamptz, now())
         ORDER BY published DESC,id DESC LIMIT 2)
    ) h
    WHERE CASE left(k.term,2)
        WHEN 'g:' THEN %(events)s WHEN 'n:' THEN %(entities)s
        WHEN '~v' THEN %(clusters)s ELSE %(keywords)s END
), pool AS MATERIALIZED (
    SELECT id, array_agg(DISTINCT channel ORDER BY channel) AS channels FROM (
        SELECT id, 'ann' AS channel FROM neighbors
        UNION ALL SELECT id, channel FROM hits
        UNION ALL SELECT jsonb_array_elements_text(s.evidence->'links'), 'links'
        FROM src s WHERE %(links)s
    ) sightings GROUP BY id
)
SELECT CASE WHEN g.ok THEN 'source' ELSE 'offline' END AS role,
       s.id,s.title,s.url,s.section,s.published,s.evidence,1::float8 AS cosine,s.clusters,
       s.generation, ARRAY(SELECT id FROM neighbors) AS neighbor_ids, NULL::text[] AS channels,
       s.prepared_ids IS NOT NULL AS prepared,
       NULLIF(current_setting('hnsw.ef_search',true),'')::int AS hnsw_ef
FROM gate g LEFT JOIN src s ON true
UNION ALL
SELECT 'candidate',a.id,a.title,a.url,a.section,a.published,a.evidence,
       1 - (a.embedding <=> s.embedding),
       CASE WHEN cardinality(s.clusters)>0 THEN {MEMBERSHIPS} ELSE ARRAY[]::text[] END, NULL, NULL, p.channels, false, NULL
-- Keep the bounded pool on the outside even with partitioned archives
-- and poor cardinality estimates for unnest / JSON links.
FROM pool p CROSS JOIN LATERAL (
    SELECT * FROM live_pipline_v2.articles WHERE id=p.id OFFSET 0
) a CROSS JOIN src s
WHERE a.id <> s.id AND a.published <= COALESCE(%(asof)s::timestamptz, now())
"""


SQL = retrieval_sql()
SAVED_IDS = """(SELECT n.ids FROM live_pipline_v2.archive_neighbors n
                WHERE n.id=a.id AND n.generation=g.generation)"""
ARCHIVE_SQL = retrieval_sql(SAVED_IDS)
REGISTRY = "AND EXISTS (SELECT FROM public.newsrec_v2c_datasets WHERE id=%(dataset)s)"
NAMED_SQL = retrieval_sql(registry=REGISTRY)
NAMED_ARCHIVE_SQL = retrieval_sql(SAVED_IDS, REGISTRY)


class Unavailable(Exception):
    pass


def signal_report(source, candidates, results):
    """Count distinct eligible candidates per retrieval path before ranking.

    Scoring is separate. A pair can share a name without either article
    appearing in the other's bounded name posting list, for example.
    """
    by_id = {row["id"]: row for row in candidates}
    for result in results:
        row = by_id[result["id"]]
        result.update(entities=row["evidence"]["names"], event_keys=row["evidence"]["groups"],
                      retrieved_by=row["channels"])
    lanes = ("ann", "keywords", "entities", "events", "clusters", "links")
    scores = dict(entities="entities", events="event", clusters="cluster", links="link",
                  context="context", freshness="freshness")
    return {
        "retrieved": {key: sum(key in row["channels"] for row in candidates) for key in lanes},
        "scored": {key: sum(result["reasons"]["weights"].get(weight, 0) > 0 for result in results)
                   for key, weight in scores.items()},
        "outgoing_links": len(source["evidence"]["links"]),
    }


def params(article_id, as_of=None, controls=Controls(), studio=False):
    from .ingestion import recipe
    return {"version": VERSION, "id": str(article_id), "asof": as_of,
            "cached_generation": None, "cached_ids": [],
            "studio": studio, "recipe": recipe() if studio else "", **asdict(controls)}


def recommend(cur, article_id, top_k=5, as_of=None, *, controls=Controls(), studio=False,
              archive_wait=False, preview=False, verify_dataset=None,
              saved_neighbors=True, archive_ef=None):
    if not 1 <= top_k <= 20:
        raise ValueError("Expected top_k between 1 and 20")
    start = perf_counter()
    archive = studio and archive_wait
    limits = ARCHIVE_LIMITS if archive else LIMITS
    ef_search = archive_ef if archive else EF_SEARCH
    if studio and preview and not controls.ann:
        limits = PREVIEW_LIMITS
    bindings = params(article_id, as_of, controls, studio)
    bindings["archive_ef"] = ef_search
    cache_key = None
    # A forced HNSW request must neither consume nor seed the repeat cache.
    if studio and controls.ann and saved_neighbors:
        info = cur.connection.info
        cache_key = (info.host, info.port, info.dbname, getattr(cur, "dataset_schema", None),
                     str(article_id), ef_search)
        with _neighbor_lock:
            cached = _neighbor_cache.get(cache_key)
            if cached:
                bindings["cached_generation"], bindings["cached_ids"] = cached
    prepared = archive and controls.ann and saved_neighbors and getattr(cur, "archive_neighbors", False)
    statement = ARCHIVE_SQL if prepared else SQL
    if verify_dataset is not None:
        statement = NAMED_ARCHIVE_SQL if prepared else NAMED_SQL
        bindings["dataset"] = verify_dataset
    cur.execute(limits + statement, bindings)
    columns = [d.name for d in cur.description]
    items = [dict(zip(columns, r)) for r in cur.fetchall()]
    source = next((item for item in items if item["role"] == "source"), None)
    if source is None:
        raise Unavailable("V2 index is not active")
    if source["id"] is None:
        raise LookupError("No published V2 article with this ID")
    if not controls.ann:
        vector_source = "off"
    elif source["prepared"]:
        vector_source = "saved"
    elif source["generation"] is not None and source["generation"] == bindings["cached_generation"]:
        vector_source = "cache"
    else:
        vector_source = "hnsw"
    if cache_key and source["generation"] and vector_source != "saved":
        with _neighbor_lock:
            _neighbor_cache[cache_key] = (source["generation"], source["neighbor_ids"])
            _neighbor_cache.move_to_end(cache_key)
            if len(_neighbor_cache) > NEIGHBOR_CACHE_SIZE:
                _neighbor_cache.popitem(last=False)
    candidates = [r for r in items if r["role"] == "candidate"]
    fetched = perf_counter()
    results, rejected = rank(source, candidates, top_k, controls=controls, prefer_recent=studio)
    report = signal_report(source, candidates, results) if studio else None
    end = perf_counter()
    return {
        **({"index_built_at": source["generation"], "signals": report,
            "archive_neighbors": source["prepared"], "saved_neighbors": saved_neighbors,
            "vector_source": vector_source,
            "hnsw_ef": source["hnsw_ef"] if vector_source == "hnsw" else None} if studio else {}),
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
