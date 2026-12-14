"""Transactional V2 publication, version isolation and online index checks."""
from __future__ import annotations

import hashlib
import json
from urllib.parse import urlsplit
from datetime import datetime, timezone

import numpy as np
from psycopg2.extras import Json, execute_values

from .datasets import scoped
from . import DIM, VERSION
from .evidence import features, posting_keys

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS live_pipline_v2;
CREATE TABLE IF NOT EXISTS live_pipline_v2.state (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    version int NOT NULL, recipe text NOT NULL, ready boolean NOT NULL DEFAULT false
);
ALTER TABLE live_pipline_v2.state ADD COLUMN IF NOT EXISTS snapshot jsonb;
CREATE TABLE IF NOT EXISTS live_pipline_v2.articles (
    id varchar(100) PRIMARY KEY, title text NOT NULL, url text NOT NULL,
    section text NOT NULL, published timestamptz NOT NULL,
    evidence jsonb NOT NULL, keys text[] NOT NULL, embedding vector(384) NOT NULL,
    fingerprint text NOT NULL, input_hash text NOT NULL
);
CREATE INDEX IF NOT EXISTS v2_recent ON live_pipline_v2.articles(published DESC,id DESC);
CREATE INDEX IF NOT EXISTS v2_sections ON live_pipline_v2.articles(section,published) INCLUDE (id);
CREATE INDEX IF NOT EXISTS v2_headlines ON live_pipline_v2.articles
    USING gin(to_tsvector('simple',title));
CREATE TABLE IF NOT EXISTS live_pipline_v2.postings (
    key text NOT NULL, published timestamptz NOT NULL,
    id varchar(100) NOT NULL REFERENCES live_pipline_v2.articles ON DELETE CASCADE,
    PRIMARY KEY (key,published,id)
);
CREATE INDEX IF NOT EXISTS v2_posting_article ON live_pipline_v2.postings(id);
CREATE INDEX IF NOT EXISTS v2_grouped ON live_pipline_v2.postings(id) WHERE left(key,8)='~v1:c:e:';
"""
INDEX = """
CREATE INDEX IF NOT EXISTS v2_hnsw ON live_pipline_v2.articles
    USING hnsw (embedding vector_cosine_ops) WITH (m=12, ef_construction=64);
ANALYZE live_pipline_v2.articles;
ANALYZE live_pipline_v2.postings;
"""
HAS_INDEX = """EXISTS (
    SELECT 1 FROM pg_index i
    JOIN pg_opclass op ON op.oid=i.indclass[0]
    JOIN pg_am am ON am.oid=op.opcmethod
    JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=i.indkey[0]
    WHERE indexrelid=to_regclass('live_pipline_v2.v2_hnsw') AND indisvalid
    AND indrelid='live_pipline_v2.articles'::regclass AND i.indpred IS NULL
    AND am.amname='hnsw' AND op.opcname='vector_cosine_ops' AND a.attname='embedding'
)"""
READY = f"""
SELECT ready AND version=%(version)s AND {HAS_INDEX} AS ok
FROM live_pipline_v2.state WHERE singleton
"""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def init(cur, recipe):
    cur.execute(DDL)
    cur.execute("""INSERT INTO live_pipline_v2.state(version,recipe) VALUES (%s,%s)
                   ON CONFLICT DO NOTHING""", (VERSION, recipe))
    check_recipe(cur, recipe)


def check_recipe(cur, recipe):
    cur.execute("SELECT version,recipe FROM live_pipline_v2.state WHERE singleton")
    if cur.fetchone() != (VERSION, recipe):
        raise ValueError("Different V2 model or feature version. Build in a fresh database.")


def check_writer(cur, expected_recipe):
    """Check a dedicated Kaggle login without inserting articles or issuing DDL."""
    check_recipe(cur, expected_recipe)
    cur.execute(f"""SELECT {HAS_INDEX}, has_database_privilege(current_database(), 'TEMP'),
        has_table_privilege('live_pipline_v2.state', 'UPDATE'),
        has_table_privilege('live_pipline_v2.articles', 'SELECT'),
        has_table_privilege('live_pipline_v2.articles', 'INSERT'),
        has_table_privilege('live_pipline_v2.articles', 'UPDATE'),
        has_table_privilege('live_pipline_v2.postings', 'SELECT'),
        has_table_privilege('live_pipline_v2.postings', 'INSERT'),
        has_table_privilege('live_pipline_v2.postings', 'DELETE')""")
    indexed, *grants = cur.fetchone()
    if not indexed:
        raise ValueError("Prepare the V2-C index in Settings before using Kaggle")
    if not all(grants):
        raise PermissionError("Missing V2-C writer privileges")


def activate(cur, *, create_index=True):
    cur.execute("SELECT EXISTS (SELECT FROM live_pipline_v2.articles)")
    if not cur.fetchone()[0]:
        raise ValueError("Cannot activate an empty V2 corpus")
    if create_index:
        cur.execute(INDEX)
    cur.execute("UPDATE live_pipline_v2.state SET ready=true WHERE version=%s", (VERSION,))
    cur.execute(READY, {"version": VERSION})
    if cur.fetchone() != (True,):
        raise ValueError("Incompatible schema or missing HNSW index")


def timestamp(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value != value or value.tzinfo is None:
        raise ValueError("Publication timestamp with timezone required")
    return value.astimezone(timezone.utc)


def web_url(value):
    value = str(value or "").strip()
    try:
        parts = urlsplit(value)
        if (len(value) <= 2048 and parts.scheme in {"http", "https"} and parts.hostname
                and parts.username is None and "\\" not in value and not any(c.isspace() for c in value)):
            return value
    except ValueError:
        pass
    return ""


def prepare(row):
    article_id = str(row.get("id") or "").strip()
    title = str(row.get("title") or "").strip()
    if not article_id or len(article_id) > 100 or not title or len(title) > 2048:
        raise ValueError("Invalid article ID or title")
    vec = np.asarray(row["embedding"], dtype=np.float32)
    if vec.shape != (DIM,) or not np.isfinite(vec).all() or not 0 < np.linalg.norm(vec) < np.inf:
        raise ValueError(f"Expected a finite non-zero {DIM}-dimensional embedding")
    published = timestamp(row["date"])
    evidence = features(title, row.get("description") or "", row.get("entities"),
                        row.get("linked_ids"))
    image = web_url(row.get("image"))
    if image:
        evidence["image"] = image
    data = (article_id, title, str(row.get("url") or "")[:2048],
            str(row.get("section") or "")[:128], published, evidence)
    vector_hash = hashlib.sha256(vec.tobytes()).hexdigest()
    input_hash = row.get("input_hash", "")
    fingerprint = digest([data, vector_hash, input_hash])
    return (*data[:5], Json(evidence), posting_keys(evidence), vec.tolist(), fingerprint, input_hash)


UPSERT = """
        INSERT INTO live_pipline_v2.articles AS a
            (id,title,url,section,published,evidence,keys,embedding,fingerprint,input_hash)
        {source}
        ON CONFLICT (id) DO UPDATE SET
            title=excluded.title,url=excluded.url,section=excluded.section,
            published=excluded.published,evidence=excluded.evidence,keys=excluded.keys,
            embedding=excluded.embedding,fingerprint=excluded.fingerprint,input_hash=excluded.input_hash
        WHERE a.fingerprint IS DISTINCT FROM excluded.fingerprint
        RETURNING id
    """


def publish(cur, rows, recipe):
    """Publish a batch in the caller's transaction, after inference."""
    check_recipe(cur, recipe)
    items = {item[0]: item for item in map(prepare, rows)}
    if not items:
        return 0
    changed = execute_values(cur, scoped(cur, UPSERT.format(source="VALUES %s")),
                             [items[i] for i in sorted(items)], fetch=True)
    return refresh_postings(cur, changed)


def refresh_postings(cur, changed):
    if changed:
        cur.execute("UPDATE live_pipline_v2.state SET snapshot=NULL WHERE snapshot IS NOT NULL")
        ids = [c[0] for c in changed]
        cur.execute("DELETE FROM live_pipline_v2.postings WHERE id=ANY(%s)", (ids,))
        cur.execute("""INSERT INTO live_pipline_v2.postings (key,published,id)
                       SELECT unnest(keys),published,id FROM live_pipline_v2.articles
                       WHERE id=ANY(%s)""", (ids,))
    return len(changed)


def withdraw(cur, ids):
    cur.execute("DELETE FROM live_pipline_v2.articles WHERE id=ANY(%s)", (list(ids),))
    removed = cur.rowcount
    if removed:
        cur.execute("UPDATE live_pipline_v2.state SET snapshot=NULL WHERE snapshot IS NOT NULL")
    return removed


def status(cur):
    cur.execute(READY, {"version": VERSION})
    ready = cur.fetchone() == (True,)
    cur.execute("""SELECT count(*),max(published),
        count(*) FILTER (WHERE jsonb_array_length(evidence->'names') > 0),
        count(*) FILTER (WHERE jsonb_array_length(evidence->'groups') > 0),
        pg_total_relation_size('live_pipline_v2.articles') +
        pg_total_relation_size('live_pipline_v2.postings'),
        pg_relation_size(to_regclass('live_pipline_v2.v2_hnsw'))
        FROM live_pipline_v2.articles""")
    keys = ("articles", "latest", "with_names", "with_event_keys", "bytes", "hnsw_bytes")
    summary = dict(ready=ready, **dict(zip(keys, cur.fetchone())))
    cur.execute("""SELECT substring(key FROM 5 FOR 3), count(*)
                   FROM live_pipline_v2.postings WHERE left(key,4)='~v1:' GROUP BY 1""")
    summary["cluster_postings"] = dict(cur.fetchall())
    return summary
