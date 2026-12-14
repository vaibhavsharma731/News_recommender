"""Read-only opt-in routes. No provisioning or inference at startup."""
import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import monotonic

import psycopg2
from fastapi import APIRouter, FastAPI, HTTPException, Query, Response
from sqlalchemy.exc import SQLAlchemyError

from db.connection import engine
from .ingestion import cursor
from .retrieval import Unavailable, recommend

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/live_pipline_v2", tags=["Live V2"])
LOOKUP_SECONDS = .45
MAX_IN_FLIGHT = 8
_workers = ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT, thread_name_prefix="live-v2")
_capacity = BoundedSemaphore(MAX_IN_FLIGHT)


def _lookup(article_id, top_k, deadline):
    with cursor(engine) as cur:
        if monotonic() >= deadline:
            raise Unavailable("Database checkout exceeded request budget")
        return recommend(cur, article_id, top_k)


async def _bounded_lookup(article_id, top_k):
    return await bounded(_lookup, article_id, top_k)


async def bounded(function, *args, timeout=None):
    deadline = monotonic() + (LOOKUP_SECONDS if timeout is None else timeout)
    if not _capacity.acquire(blocking=False):
        raise Unavailable("V2 lookup capacity exhausted")
    try:
        work = _workers.submit(function, *args, deadline)
    except Exception:
        _capacity.release()
        raise
    # A timeout cannot stop a running DB driver. Keep its slot until the
    # worker really exits, including on HTTP cancellation or pool starvation.
    work.add_done_callback(lambda _: _capacity.release())
    return await asyncio.wait_for(asyncio.wrap_future(work), deadline - monotonic())


@router.get("/recommend")
async def related(response: Response, article_id: str = Query(min_length=1, max_length=100),
                  top_k: int = Query(default=5, ge=1, le=20)):
    response.headers["Cache-Control"] = "no-store"
    if engine is None:
        raise HTTPException(503, "V2 database unavailable")
    if not article_id.strip() or "\x00" in article_id:
        raise HTTPException(422, "Invalid article ID")
    try:
        return await _bounded_lookup(article_id.strip(), top_k)
    except LookupError as exc:
        raise HTTPException(404, "Published article not found") from exc
    except (Unavailable, asyncio.TimeoutError, SQLAlchemyError, psycopg2.Error) as exc:
        log.warning("V2 lookup failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Live V2 unavailable") from exc


def register(app):
    if os.getenv("NEWSREC_LIVE_V2_ENABLED") == "1":
        app.include_router(router)


# Optional standalone process with no Reader, administrative routes or ML startup.
app = FastAPI(title="NewsRec Live V2", docs_url=None, redoc_url=None, openapi_url=None)
register(app)
