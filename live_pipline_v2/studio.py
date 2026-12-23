"""Independent V2-C workbench. The request path never loads a model."""
import asyncio
import logging
import os
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from time import monotonic

import numpy as np
import psycopg2
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from pydantic import BaseModel, Field

from .datasets import DEFAULT, ID, DatasetCursor, catalog, register, registered, schema_for

from api.admin_routes import _authorize
from db.connection import engine
from monitoring.activity import serving
from . import VERSION
from .build import worker_url
from .clustering import affinity, anchor, group_key
from .controls import Controls
from .ingestion import cursor, recipe, writer
from .jobs import current_job, start_job
from .retrieval import EF_SEARCH, Unavailable, recommend
from .routes import bounded
from .storage import INDEX, READY, init

log = logging.getLogger(__name__)
LOCAL = {"localhost", "127.0.0.1", "::1"}
# Allow the status check, anchor query and hosted connection round trips.
# Ranking has a separate deadline and shares the same bounded worker pool.
CATALOG_SECONDS = 7.0
# The interactive archive can wait for a cold index on disk. The shared worker
# limit and the normal serving deadline still apply to their respective paths.
ARCHIVE_SECONDS = 20.0


def local(request):
    return (request.client and request.client.host in LOCAL and request.url.hostname in LOCAL
            and not os.getenv("RENDER"))


def can_build(request):
    return bool(local(request) and engine is not None and engine.url.host in LOCAL
                and os.getenv("NEWSREC_V2C_COMPUTE", "1") == "1")


async def protect(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not local(request) and os.getenv("NEWSREC_V2C_ENABLED") != "1":
        raise HTTPException(403, "Open V2-C on the local backend")
    if engine is None:
        raise HTTPException(503, "Connect PostgreSQL to use Live V2-C")


router = APIRouter(prefix="/api/v2c", tags=["Live V2-C"], dependencies=[Depends(protect)])


@lru_cache(maxsize=1)
def hosted_reads(primary):
    # Studio uses schema-qualified SQL. Avoid the application pool's per-checkout
    # search_path transaction, BEGIN and COMMIT across regions. Each lookup sends
    # SET LOCAL and its SELECT together in one implicit PostgreSQL transaction.
    return create_engine(primary.url, isolation_level="AUTOCOMMIT",
                         pool_size=4, max_overflow=4, pool_timeout=1,
                         connect_args={"connect_timeout": 4, "options":
                                       "-c default_transaction_read_only=on -c statement_timeout=5000"})


def read_engine():
    return hosted_reads(engine) if os.getenv("RENDER") else engine


def run_read(dataset, operation, deadline):
    if not os.getenv("RENDER"):
        with cursor(engine, dataset) as cur:
            return operation(cur)
    # The first real query doubles as the pool health check. Retry a broken
    # connection once, never a SQL error or timeout on a healthy connection.
    for attempt in range(2):
        connection = read_engine().raw_connection()
        try:
            with connection.cursor(cursor_factory=DatasetCursor) as cur:
                cur.dataset_schema = schema_for(dataset)
                return operation(cur)
        except (psycopg2.OperationalError, psycopg2.InterfaceError):
            if not connection.closed:
                raise
            connection.invalidate()
            if attempt or monotonic() >= deadline:
                raise
        finally:
            connection.close()


def require_dataset(cur, dataset, *, archive=False):
    try:
        if registered(cur, dataset, archive=archive):
            return
    except psycopg2.errors.UndefinedTable:
        pass
    raise HTTPException(404, "Unknown V2-C database. Choose one from Computation.")


# A hint about table availability only. The SQL still checks the registry
# and published generation on every request, even on the single-trip path.
_archive_schemas = set()


def read(op, args, start, dataset, deadline):
    def execute(cur):
        if op is lookup:
            return lookup(cur, *args, dataset=dataset, start=start, deadline=deadline)
        require_dataset(cur, dataset)
        if monotonic() >= deadline:
            raise Unavailable()
        result = op(cur, *args)
        if op is snapshot and result.get("has_neighbor_table") and os.getenv("RENDER"):
            _archive_schemas.add(cur.dataset_schema)
        return result

    return run_read(dataset, execute, deadline)


async def query(op, *args, timeout=None, dataset=DEFAULT):
    start = monotonic()
    try:
        result = await bounded(read, op, args, start, dataset, timeout=timeout)
    except LookupError as exc:
        raise HTTPException(404, "This article is no longer published") from exc
    except (Unavailable, asyncio.TimeoutError, SQLAlchemyError, psycopg2.Error) as exc:
        log.warning("V2-C read failed (%s)", type(exc).__name__)
        raise HTTPException(503, "V2-C unavailable. Refresh status and retry") from exc
    if "timing_ms" in result:
        result["timing_ms"]["server"] = round((monotonic() - start) * 1000, 3)
    return result


def snapshot(cur):
    # Applies to the entire catalog transaction, including the subsequent
    # filters or article page. A cold partitioned index can exceed 350 ms.
    cur.execute("SET LOCAL statement_timeout='5s'; SELECT to_regclass('live_pipline_v2.state')")
    if not cur.fetchone()[0]:
        return dict(initialized=False, ready=False, reason="Create the V2-C corpus in Settings")
    cur.execute(f"""SELECT ok, recipe=%(recipe)s AND version=%(version)s, to_jsonb(s)->'snapshot',
                          to_regclass('live_pipline_v2.v2_hnsw') IS NULL
                          AND NOT EXISTS (SELECT FROM live_pipline_v2.articles),
                          has_table_privilege(to_regclass('live_pipline_v2.archive_neighbors'), 'SELECT')
                   FROM live_pipline_v2.state s CROSS JOIN ({READY}) availability""",
                dict(version=VERSION, recipe=recipe()))
    active, compatible, info, needs_index, neighbors = cur.fetchone() or (False, False, None, False, False)
    if not compatible:
        return dict(initialized=True, compatible=False, ready=False, reason="Incompatible model versions. Use a fresh V2 database")
    if not active or not info or info["mode"] != "c":
        if needs_index:
            return dict(initialized=True, needs_index=True, ready=False, reason="Prepare the empty V2-C index in Settings")
        return dict(initialized=True, ready=False, reason="V2-C corpus created · awaiting publication")
    return dict(initialized=True, ready=True, has_neighbor_table=bool(neighbors), **info)


def can_initialize(request):
    # A hosted read-only deployment must opt into full V2-C jobs before schema writes.
    return can_build(request) or (os.getenv("NEWSREC_KAGGLE_JOBS") == "1"
                                 and os.getenv("NEWSREC_KAGGLE_V2C") == "1")


@router.post("/initialize", dependencies=[Depends(_authorize)])
def initialize(request: Request, dataset: str = Query(DEFAULT, pattern=ID)):
    return prepare(request, dataset)


class NewDataset(BaseModel):
    id: str = Field(pattern=ID)
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=500)


@router.get("/datasets")
def datasets(request: Request, counts: bool = False):
    items = run_read(DEFAULT, lambda cur: catalog(cur, counts=counts), monotonic() + CATALOG_SECONDS)
    return {"datasets": items, "can_initialize": can_initialize(request)}


@router.post("/datasets", status_code=201, dependencies=[Depends(_authorize)])
def create_dataset(request: Request, body: NewDataset):
    if not body.name.strip() or "\x00" in body.name + body.description:
        raise HTTPException(422, "Enter a database name and valid description.")
    state = prepare(request, body.id, body)
    return dict(id=body.id, name=body.name.strip(), schema=schema_for(body.id), **state)


def prepare(request, dataset, new=None):
    """Register and initialize atomically. Never replace an existing schema."""
    if not can_initialize(request):
        raise HTTPException(403, "This backend has V2-C writes disabled")
    try:
        with writer(engine), cursor(engine, dataset) as cur:
            cur.execute("SET LOCAL lock_timeout='2s'")
            if new:
                if not register(cur, dataset, new.name.strip(), new.description.strip()):
                    raise HTTPException(409, "This database ID is reserved or already exists.")
            else:
                require_dataset(cur, dataset)
            state = snapshot(cur)
            if state.get("compatible") is False:
                raise HTTPException(409, state["reason"])
            # Prepare an empty index under the schema owner. A dedicated Kaggle
            # writer must not need CREATE, ALTER or ownership to publish a CSV.
            if state["initialized"] and not state.get("needs_index"):
                return state
            cur.execute("SET LOCAL statement_timeout='12s'")
            if not state["initialized"]:
                init(cur, recipe())
            cur.execute(INDEX)
            return snapshot(cur)
    except RuntimeError as exc:
        raise HTTPException(409, "A V2-C writer is busy. Retry after the current build.") from exc
    except ValueError as exc:
        raise HTTPException(409, "Incompatible V2 corpus. Use a fresh database.") from exc
    except (SQLAlchemyError, psycopg2.Error) as exc:
        log.warning("V2-C setup failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Check primary database access, schema permissions and pgvector.") from exc


@router.get("/status")
async def status(request: Request, dataset: str = Query(DEFAULT, pattern=ID)):
    import config
    writable = can_build(request)
    job = current_job() if writable else None
    return {**await query(snapshot, timeout=CATALOG_SECONDS, dataset=dataset),
            "dataset": dataset, "schema": schema_for(dataset),
            "can_build": writable, "can_initialize": can_initialize(request),
            "worker_configured": bool(writable and worker_url() and config.REMOTE_MODEL_TOKEN),
            "job": job if job and job.get("dataset", DEFAULT) == dataset else None}


IST = timezone(timedelta(hours=5, minutes=30))
# Keep just the last fully published catalog per process. The readiness and
# registration checks still run on every request, including after publication.
_last_filters = (None, None)


def sections(cur):
    global _last_filters
    state = snapshot(cur)
    if not state["ready"]:
        raise Unavailable()
    key = (engine, cur.dataset_schema, state.get("built_at"), state.get("articles"))
    cached_key, cached = _last_filters
    if state.get("built_at") and key == cached_key:
        return cached
    cur.execute("""SELECT section, extract(year FROM published AT TIME ZONE 'Asia/Kolkata')::int AS yr,
                          count(*), min(published), max(published)
                   FROM live_pipline_v2.articles WHERE published <= now()
                   GROUP BY GROUPING SETS ((section), (yr))
                   ORDER BY yr DESC NULLS LAST, count(*) DESC, section""")
    years, sections = [], []
    for name, year, count, first, last in cur.fetchall():
        if year is not None:
            years.append(dict(year=year, count=count, first_day=first.astimezone(IST).date(),
                              last_day=last.astimezone(IST).date()))
        elif name and len(sections) < 150:
            sections.append(dict(name=name, count=count))
    result = dict(years=years, sections=sections)
    # Scheduled stories can become visible without a new build.
    if state.get("built_at") and sum(row["count"] for row in years) == state.get("articles"):
        _last_filters = (key, result)
    return result


@router.get("/filters")
async def filters(dataset: str = Query(DEFAULT, pattern=ID)):
    return await query(sections, timeout=CATALOG_SECONDS, dataset=dataset)


def search(cur, q, before, last_id, size, section, start, end, grouped, shuffle, avoid,
           match="auto", oldest=False, has_event_key=False, pool=False):
    if not snapshot(cur)["ready"]:
        raise Unavailable()
    headline = "to_tsvector('simple',a.title) @@ plainto_tsquery('simple',%(q)s)"
    predicate = {
        "auto": f"a.id=%(q)s OR {headline}",
        "headline": headline,
        "phrase": "to_tsvector('simple',a.title) @@ phraseto_tsquery('simple',%(q)s)",
        "id": "a.id=%(q)s",
    }[match] if q else "TRUE"
    direction, compare = ("ASC", ">") if oldest else ("DESC", "<")
    # Draw across all eligible IDs, fetching the larger evidence only for the winners.
    # Deprioritise the last pick so a single matching article is still selectable.
    order = "(a.id = %(avoid)s), random()" if shuffle or pool else f"a.published {direction}, a.id {direction}"
    cur.execute(f"""WITH picks AS (
        SELECT a.id FROM live_pipline_v2.articles a WHERE a.published <= now()
        AND ({predicate})
        AND (%(section)s='' OR a.section=%(section)s)
        AND (%(start)s IS NULL OR a.published >= %(start)s)
        AND (%(end)s IS NULL OR a.published < %(end)s)
        AND (NOT %(has_event_key)s OR a.id IN (
            SELECT id FROM live_pipline_v2.postings
            WHERE key >= 'g' AND key < 'h' AND left(key,2)='g:'))
        AND (%(grouped)s IS NULL OR %(grouped)s = EXISTS (
            SELECT 1 FROM live_pipline_v2.postings p WHERE p.id=a.id AND left(p.key,8)='~v1:c:e:'))
        AND (%(before)s IS NULL OR (a.published,a.id){compare}(%(before)s,%(last_id)s))
        ORDER BY {order} LIMIT %(limit)s)
        SELECT id,title,url,section,published,evidence->>'image' AS image,
               evidence->'groups' AS event_keys
        FROM picks JOIN live_pipline_v2.articles USING(id) ORDER BY published {direction},id {direction}""",
                dict(q=q, before=before, last_id=last_id, limit=1 if shuffle else size if pool else size + 1,
                     section=section, start=start, end=end, grouped=grouped, avoid=avoid,
                     has_event_key=has_event_key))
    cols = [d.name for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    return dict(articles=rows[:size], more=len(rows) > size)


@router.get("/articles")
async def articles(q: str = Query("", max_length=160), before: datetime | None = None,
                   last_id: str = Query("", max_length=100), size: int = Query(12, ge=1, le=40),
                   section: str = Query("", max_length=160), from_day: date | None = None,
                   to_day: date | None = None, grouped: bool | None = None,
                   shuffle: bool = False, pool: bool = False, avoid: str = Query("", max_length=100),
                   match: str = Query("auto", pattern="^(auto|headline|phrase|id)$"),
                   oldest: bool = False, has_event_key: bool = False,
                   dataset: str = Query(DEFAULT, pattern=ID)):
    if ("\x00" in q + last_id + section + avoid or bool(before) != bool(last_id)
            or (pool and shuffle) or (before and (before.tzinfo is None or shuffle or pool))):
        raise HTTPException(422, "Invalid search or page cursor")
    if to_day == date.max or (from_day and to_day and from_day > to_day):
        raise HTTPException(422, "Choose a valid date range in IST")
    start = datetime.combine(from_day, time.min, IST) if from_day else None
    end = datetime.combine(to_day + timedelta(days=1), time.min, IST) if to_day else None
    return await query(search, q.strip(), before, last_id, size, section.strip(),
                       start, end, grouped, shuffle, avoid, match, oldest, has_event_key, pool,
                       timeout=CATALOG_SECONDS, dataset=dataset)


def lookup(cur, article_id, top_k, controls, archive_wait=False, preview=False,
           saved_neighbors=True, archive_ef=None, *, dataset, start, deadline):
    def fetch(verify_dataset=None):
        checked_out = monotonic()
        if checked_out >= deadline:
            raise Unavailable()
        result = recommend(cur, article_id, top_k, controls=controls, studio=True,
                           archive_wait=archive_wait, preview=preview, verify_dataset=verify_dataset,
                           saved_neighbors=saved_neighbors, archive_ef=archive_ef)
        result["timing_ms"]["dispatch_and_checkout"] = round((checked_out - start) * 1000, 3)
        return result

    hosted = bool(os.getenv("RENDER")) and dataset != DEFAULT
    use_archive = archive_wait and controls.ann and saved_neighbors
    # Only the optional table needs discovery. Live HNSW and preview can
    # validate the selected dataset in the retrieval statement immediately.
    if hosted and (not use_archive or cur.dataset_schema in _archive_schemas):
        cur.archive_neighbors = use_archive
        try:
            return fetch(dataset)
        except (psycopg2.errors.UndefinedTable, psycopg2.errors.InvalidSchemaName,
                psycopg2.errors.InsufficientPrivilege, Unavailable):
            # Recheck access after an unregistration, table removal or privilege change.
            _archive_schemas.discard(cur.dataset_schema)
    require_dataset(cur, dataset, archive=use_archive)
    if hosted and use_archive and cur.archive_neighbors:
        _archive_schemas.add(cur.dataset_schema)
    return fetch()


def explain_event(cur, article_id, match_id, generation):
    """Check both memberships and the original report in one published snapshot."""
    cur.execute(f"""
        SET LOCAL statement_timeout='5s';
        WITH shared AS (
            SELECT p.key FROM live_pipline_v2.postings p
            JOIN live_pipline_v2.postings m ON m.key=p.key
            WHERE p.id=%(article)s AND m.id=%(match)s AND left(p.key,8)='~v1:c:e:'
            AND p.published<=now() AND m.published<=now()
        ), first_report AS (
            SELECT p.key,p.id FROM live_pipline_v2.postings p JOIN shared s USING(key)
            WHERE p.published<=now() ORDER BY p.published,p.id COLLATE "C" LIMIT 1
        )
        SELECT f.key, f.id, a.id, a.title, a.published, a.evidence,
               substring(vector_send(a.embedding) FROM 5)
        FROM first_report f JOIN live_pipline_v2.articles a
          ON a.id IN (f.id,%(article)s,%(match)s)
        CROSS JOIN live_pipline_v2.state st CROSS JOIN ({READY}) gate
        WHERE a.published<=now() AND gate.ok AND st.singleton AND st.recipe=%(recipe)s
          AND st.snapshot->>'mode'='c' AND st.snapshot->>'built_at'=%(generation)s
    """, dict(article=article_id, match=match_id, version=VERSION,
              recipe=recipe(), generation=generation))
    rows = {}
    for key, root_id, aid, title, published, features, binary in cur.fetchall():
        vector = np.frombuffer(binary, dtype=">f4").astype(np.float32)
        vector /= np.linalg.norm(vector)
        rows[aid] = dict(id=aid, title=title, published=published, evidence=features, vector=vector)
    if (not rows or not {root_id, article_id, match_id} <= rows.keys()
            or key != group_key(root_id, "c", "e")):
        raise HTTPException(409, "The published event could not be verified. Run live again.")
    first = rows[root_id]
    root = anchor(first, first["vector"], "c", "e")
    comparisons = []
    for aid in (article_id, match_id):
        if aid == root_id:
            continue
        row = rows[aid]
        detail = {"id": aid}
        # Recompute against the original report, never against an arbitrary
        # pair of siblings. The postings, not this replay, prove membership.
        if not affinity(row, row["vector"], root, "e", evidence=detail):
            detail = {"id": aid, "unverified": True}
        comparisons.append(detail)
    return {"root": {"id": root_id, "title": first["title"], "published": root.published},
            "comparisons": comparisons}


@router.get("/event-evidence")
async def event_evidence(article_id: str = Query(min_length=1, max_length=100),
                         match_id: str = Query(min_length=1, max_length=100),
                         generation: str = Query(min_length=1, max_length=64),
                         dataset: str = Query(DEFAULT, pattern=ID)):
    if article_id == match_id or any("\x00" in s for s in (article_id, match_id, generation)):
        raise HTTPException(422, "Choose two different published articles")
    return await query(explain_event, article_id, match_id, generation,
                       timeout=CATALOG_SECONDS, dataset=dataset)


@router.get("/preview")
async def preview(article_id: str = Query(min_length=1, max_length=100),
                  top_k: int = Query(5, ge=1, le=20), controls: Controls = Depends(),
                  dataset: str = Query(DEFAULT, pattern=ID)):
    """Best-effort shortlist while the full archive lookup runs."""
    if not article_id.strip() or "\x00" in article_id:
        raise HTTPException(422, "Invalid article ID")
    data = await query(lookup, article_id.strip(), min(top_k, 5), replace(controls, ann=False),
                       False, True, timeout=CATALOG_SECONDS, dataset=dataset)
    return {"article_id": data["article_id"], "index_built_at": data["index_built_at"],
            "results": [{k: item[k] for k in ("id", "title", "published", "section", "url", "image")}
                        for item in data["results"]]}


@router.get("/recommend")
async def run_live(response: Response, article_id: str = Query(min_length=1, max_length=100),
                   top_k: int = Query(5, ge=1, le=20), controls: Controls = Depends(),
                   dataset: str = Query(DEFAULT, pattern=ID), archive_wait: bool = False,
                   saved_neighbors: bool = True,
                   archive_ef: int | None = Query(None, ge=41, le=EF_SEARCH)):
    if not article_id.strip() or "\x00" in article_id:
        raise HTTPException(422, "Invalid article ID")
    with serving("v2c") as sample:
        result = await query(lookup, article_id.strip(), top_k, controls, archive_wait, False,
                             saved_neighbors, archive_ef,
                             timeout=ARCHIVE_SECONDS if archive_wait else None, dataset=dataset)
        sample["count"] = len(result["results"])
    response.headers["Server-Timing"] = ", ".join(
        f"{k};dur={v}" for k, v in result["timing_ms"].items() if k != "total")
    return result


@router.post("/compute", status_code=202)
async def compute(request: Request, refresh_only: bool = False,
                  batch_size: int = Query(128, ge=1, le=512), dataset: str = Query(DEFAULT, pattern=ID)):
    origin = request.headers.get("origin", "")
    if (not can_build(request) or request.headers.get("x-newsrec-compute") != "v2c"
            or (origin and origin != str(request.base_url).rstrip("/"))):
        raise HTTPException(403, "Compute requires the local dashboard and a local database")
    if dataset != DEFAULT:
        await query(snapshot, timeout=CATALOG_SECONDS, dataset=dataset)
    return await start_job(request, engine, batch_size, refresh_only, dataset)
