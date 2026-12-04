"""Warm live search pages without loading a corpus or model into Python.

Only warm when shared_buffers can hold ALL selected search relations plus a
reserve. Otherwise warming would evict the very pages it is meant to retain.
No database memory settings are changed by application startup.
"""
import os
import time

from sqlalchemy import text


def cache_fits(shared_bytes, relation_bytes):
    return relation_bytes <= shared_bytes * 0.75


def prepare_live_search_cache(engine):
    if os.getenv("NEWSREC_WARM_LIVE_INDEXES", "1") == "0":
        return {"state": "disabled"}
    with engine.connect() as db:
        shared = int(db.execute(text("SELECT pg_size_bytes(current_setting('shared_buffers'))")).scalar())
        relations = db.execute(text("""
            SELECT c.oid, n.nspname, c.relname, pg_relation_size(c.oid) AS bytes
            FROM public.datasets d
            JOIN pg_namespace n ON n.nspname=d.schema_name
            JOIN pg_class c ON c.relnamespace=n.oid
            WHERE d.pipeline_type='live' AND c.relname IN
                ('articles_embedding_idx', 'article_story_search_gin',
                 'article_story_search', 'article_story_search_pkey')
            ORDER BY n.nspname, c.relname
        """)).mappings().all()
        size = sum(int(r["bytes"]) for r in relations)
        details = {"shared_buffers_mb": round(shared / 1048576),
                   "search_relations_mb": round(size / 1048576)}
        if not relations:
            return {"state": "no_live_indexes", **details}
        if not cache_fits(shared, size):
            return {"state": "insufficient_database_cache", **details}
        if not db.execute(text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname='pg_prewarm')")).scalar():
            return {"state": "pg_prewarm_not_installed", **details}
        # Sequential page reads during startup, not random I/O on a reader request.
        start = time.perf_counter()
        for relation in relations:
            db.execute(text("SELECT pg_prewarm(CAST(:oid AS regclass), 'buffer')"),
                       {"oid": relation["oid"]})
        return {"state": "warmed", "duration_ms": round((time.perf_counter()-start)*1000, 1),
                "relations": len(relations), **details}
