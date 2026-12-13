"""Independent V2-C workbench. The request path never loads a model."""
import asyncio
import logging
import os
from datetime import datetime
from time import monotonic

import psycopg2
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.exc import SQLAlchemyError

from db.connection import engine
from . import VERSION
from .build import worker_url
from .controls import Controls
from .ingestion import cursor, recipe
from .jobs import current_job, start_job
from .retrieval import Unavailable, recommend
from .routes import bounded
from .storage import READY

log = logging.getLogger(__name__)
LOCAL = {"localhost", "127.0.0.1", "::1"}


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


def read(op, args, start, deadline):
    with cursor(engine) as cur:
        checked_out = monotonic()
        if checked_out >= deadline:
            raise Unavailable()
        result = op(cur, *args)
    if "timing_ms" in result:
        result["timing_ms"]["dispatch_and_checkout"] = round((checked_out - start) * 1000, 3)
    return result


async def query(op, *args):
    start = monotonic()
    try:
        result = await bounded(read, op, args, start)
    except LookupError as exc:
        raise HTTPException(404, "This article is no longer published") from exc
    except (Unavailable, asyncio.TimeoutError, SQLAlchemyError, psycopg2.Error) as exc:
        log.warning("V2-C read failed (%s)", type(exc).__name__)
        raise HTTPException(503, "V2-C unavailable. Refresh status and retry") from exc
    if "timing_ms" in result:
        result["timing_ms"]["server"] = round((monotonic() - start) * 1000, 3)
    return result


def snapshot(cur):
    cur.execute("SET LOCAL statement_timeout='350ms'; SELECT to_regclass('live_pipline_v2.state')")
    if not cur.fetchone()[0]:
        return dict(ready=False, reason="Build the V2-C index in Compute")
    cur.execute(f"""SELECT ok, recipe=%(recipe)s, to_jsonb(s)->'snapshot'
                   FROM live_pipline_v2.state s CROSS JOIN ({READY}) availability""",
                dict(version=VERSION, recipe=recipe()))
    active, compatible, info = cur.fetchone() or (False, False, None)
    if not compatible:
        return dict(ready=False, reason="Incompatible model versions. Use a fresh V2 database")
    if not active or not info or info["mode"] != "c":
        return dict(ready=False, reason="Build or refresh event groups in Compute")
    return dict(ready=True, **info)


@router.get("/status")
async def status(request: Request):
    import config
    writable = can_build(request)
    return {**await query(snapshot), "can_build": writable,
            "worker_configured": bool(writable and worker_url() and config.REMOTE_MODEL_TOKEN),
            "job": current_job() if writable else None}


def search(cur, q, before, last_id, size):
    if not snapshot(cur)["ready"]:
        raise Unavailable()
    cur.execute("""SET LOCAL statement_timeout='350ms';
        SELECT id,title,url,section,published,evidence->>'image' AS image
        FROM live_pipline_v2.articles WHERE published <= now()
        AND (%(q)s='' OR id=%(q)s OR to_tsvector('simple',title) @@ plainto_tsquery('simple',%(q)s))
        AND (%(before)s::timestamptz IS NULL OR
             (published,id)<(%(before)s::timestamptz,%(last_id)s))
        ORDER BY published DESC,id DESC LIMIT %(limit)s""",
                dict(q=q, before=before, last_id=last_id, limit=size + 1))
    cols = [d.name for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    return dict(articles=rows[:size], more=len(rows) > size)


@router.get("/articles")
async def articles(q: str = Query("", max_length=160), before: datetime | None = None,
                   last_id: str = Query("", max_length=100), size: int = Query(12, ge=1, le=40)):
    if ("\x00" in q + last_id or bool(before) != bool(last_id)
            or (before and before.tzinfo is None)):
        raise HTTPException(422, "Invalid search or page cursor")
    return await query(search, q.strip(), before, last_id, size)


def lookup(cur, article_id, top_k, controls):
    return recommend(cur, article_id, top_k, controls=controls, studio=True)


@router.get("/recommend")
async def run_live(response: Response, article_id: str = Query(min_length=1, max_length=100),
                   top_k: int = Query(5, ge=1, le=20), controls: Controls = Depends()):
    if not article_id.strip() or "\x00" in article_id:
        raise HTTPException(422, "Invalid article ID")
    result = await query(lookup, article_id.strip(), top_k, controls)
    response.headers["Server-Timing"] = ", ".join(
        f"{k};dur={v}" for k, v in result["timing_ms"].items() if k != "total")
    return result


@router.post("/compute", status_code=202)
async def compute(request: Request, refresh_only: bool = False,
                  batch_size: int = Query(128, ge=1, le=512)):
    origin = request.headers.get("origin", "")
    if (not can_build(request) or request.headers.get("x-newsrec-compute") != "v2c"
            or (origin and origin != str(request.base_url).rstrip("/"))):
        raise HTTPException(403, "Compute requires the local dashboard and a local database")
    return await start_job(request, engine, batch_size, refresh_only)
