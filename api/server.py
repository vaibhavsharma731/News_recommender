"""
FastAPI REST API — News Recommender Backend
Exposes all recommender functionality as JSON endpoints for the frontend.
Run:  python api/server.py
"""
import sys
import os
import time
import math
import threading
import traceback
import json
from contextlib import asynccontextmanager
from datetime import date as date_type, datetime, time as datetime_time, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sqlalchemy import func, text
from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

import config
from src.recommender import METHODS, Recommender
from src.calibration import ConfidenceCalibrator
from src.evidence import build_evidence_reason, evaluate_signal_agreement
from src.scoring import boost_parts, mmr, rank_adjusted_dense_norm, self_normalized_bm25
from src.story_signals import classify_story_match
from api.editor_routes import router as editor_router
from api.model_routes import router as model_router, model_status, require_models, require_live_models
from api.monitoring_routes import router as monitoring_router, record_live_query
from api.dataset_routes import router as dataset_router
from api.admin_routes import router as admin_router

from db.connection import SessionLocal, ensure_schema, resolve_schema, set_search_path
from db.repository import ArticleRepository, LIVE_PUBLICATION_ZONE
from db.dataset_repository import DatasetRepository
from db.models import Article

from collections import OrderedDict

# ─── Industrial Scale: In-Memory TTL Cache for Sub-1ms Trending/Live Queries ──
class RecommendationCache:
    """Thread-safe LRU + TTL cache to serve hot stories in < 1ms with 0 CPU/GPU load."""
    def __init__(self, maxsize: int = 3000, ttl_seconds: int = 300):
        self.maxsize = maxsize
        self.ttl = ttl_seconds
        self._data = OrderedDict()
        self._lock = threading.Lock()
        self._pipeline_version = config.get_pipeline_version()

    def ensure_version(self, version):
        """Drop every old response when scoring taxonomy/configuration changes."""
        with self._lock:
            if version != self._pipeline_version:
                self._data.clear()
                self._pipeline_version = version

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            if key not in self._data:
                return None
            val, expiry = self._data[key]
            if time.time() > expiry:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return val

    def set(self, key: str, value: dict):
        with self._lock:
            if key in self._data:
                del self._data[key]
            elif len(self._data) >= self.maxsize:
                self._data.popitem(last=False)
            self._data[key] = (value, time.time() + self.ttl)

    def clear(self):
        with self._lock:
            self._data.clear()

_rec_cache = RecommendationCache(maxsize=3000, ttl_seconds=300)

# ─── App lifecycle and setup ──────────────────────────────────────────────────
_reload_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from db.connection import cached_engine, use_store, init_db
    if cached_engine is not None:
        with use_store("cached"):
            try:
                init_db()
            except Exception:
                print("[Startup] Cached database unavailable; live database remains independent.")
    try:
        ensure_schema()  # idempotent: adds new columns to existing tables if needed
    except Exception as e:
        print(f"[Startup] Schema check skipped: {e}")
    if cached_engine is not None:
        from api.store_routing import refresh_default_store
        try:
            refresh_default_store()
        except Exception:
            print("[Startup] Using the last recorded default dataset location.")

    # Remember the Admin-selected Kaggle worker across Render restarts without
    # loading either neural model during startup.
    try:
        from db.runtime_settings import get_runtime_setting, local_worker_url, on_render
        if on_render():
            with use_store("cached"), SessionLocal() as db:
                saved_worker = get_runtime_setting(db, "precompute_model_url") or get_runtime_setting(db, "remote_model_url")
                saved_live_worker = get_runtime_setting(db, "live_model_url")
                if not saved_worker and cached_engine is not None:
                    with use_store("live"), SessionLocal() as legacy:
                        saved_worker = get_runtime_setting(legacy, "remote_model_url")
                    if saved_worker:
                        from db.runtime_settings import set_runtime_setting
                        set_runtime_setting(db, "remote_model_url", saved_worker)
        else:
            saved_worker = local_worker_url("precompute")
            saved_live_worker = local_worker_url("live")
        if saved_worker:
            config.REMOTE_MODEL_URL = saved_worker.rstrip("/")
            config.PRECOMPUTE_MODEL_URL = saved_worker.rstrip("/")
            config.USE_NEURAL_MODELS = True
        if saved_live_worker and not config.LIVE_CPU:
            config.LIVE_MODEL_URL = saved_live_worker.rstrip("/")
    except Exception as e:
        print(f"[Startup] Saved worker URL could not be loaded: {e}")

    try:
        with SessionLocal() as db:
            closed = ArticleRepository.fail_orphaned_jobs(db)
            if closed:
                print(f"[Startup] Marked {closed} interrupted ingestion job(s) as failed.")
    except Exception as e:
        print(f"[Startup] Could not clean up old jobs: {e}")

    # Live serving and saved recommendations need no neural model. Loading the
    # default in-memory engine here competed for several GB of RAM and disk I/O
    # with live indexes. get_recommender() still builds it lazily when requested.
    try:
        from db.connection import engine
        from db.live_readiness import prepare_live_search_cache
        _app.state.live_search_cache = prepare_live_search_cache(engine)
        print(f"[Startup] Live search cache: {_app.state.live_search_cache}")
    except Exception as e:
        _app.state.live_search_cache = {"state": "warmup_failed", "error": str(e)}
        print(f"[Startup] Live search cache warmup skipped: {e}")
    yield


app = FastAPI(
    title="News Recommender API",
    description="News recommendation engine built on Indian Express articles.",
    version="2.0.0",
    lifespan=lifespan,
)

# Allowed origins configuration: read from ALLOWED_ORIGINS env or default to localhost
_env_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
allowed_origins = [o.strip() for o in _env_origins.split(",") if o.strip()] if _env_origins else [
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins if allowed_origins != ["*"] else ["*"],
    allow_credentials=True if allowed_origins != ["*"] else False,
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.store_routing import bind_database
app.middleware("http")(bind_database)

# Include Database, Editor, Monitoring, and Dataset Routers
app.include_router(editor_router)
app.include_router(model_router)
app.include_router(monitoring_router)
app.include_router(dataset_router)
app.include_router(admin_router)

# ─── Globals & PostgreSQL Sync ────────────────────────────────────────────────
rec: Optional[Recommender] = None
articles: pd.DataFrame = pd.DataFrame()
_recommenders: Dict[str, Recommender] = {}
_dataset_identities: Dict[str, dict] = {}
_schema_bounds_cache: Dict[str, tuple[float, int, Any]] = {}


def _get_schema_bounds(db, schema: str) -> tuple[int, Any]:
    """Cached per-schema (max_views, max_date) to eliminate 2 aggregate scans per search."""
    now = time.monotonic()
    cached = _schema_bounds_cache.get(schema)
    if cached and now < cached[0]:
        return cached[1], cached[2]
    max_views = int(db.query(func.max(Article.page_views)).scalar() or 1)
    max_date = db.query(func.max(Article.date)).scalar()
    _schema_bounds_cache[schema] = (now + 120.0, max_views, max_date)
    return max_views, max_date


def _get_dataset_identity(dataset_id: str) -> Optional[dict]:
    key = (dataset_id or "default").strip()
    with _reload_lock:
        cached = _dataset_identities.get(key)
    if cached:
        return cached
    with SessionLocal() as db:
        identity = DatasetRepository.get_dataset_identity(db, key)
    if identity:
        with _reload_lock:
            _dataset_identities[key] = identity
    return identity


def invalidate_dataset_runtime(dataset_id: str = "default") -> None:
    """Drop stale response/engine state after any dataset mutation."""
    global rec, articles
    ds_key = (dataset_id or "default").strip()
    _rec_cache.clear()
    with _reload_lock:
        _dataset_identities.clear()
        _schema_bounds_cache.clear()
        _recommenders.pop(ds_key, None)
        if ds_key in ("default", "public"):
            rec, articles = None, pd.DataFrame()


def get_recommender(dataset_id: Optional[str] = "default") -> Optional[Recommender]:
    """Retrieves or lazily loads the Recommender instance for a specific dataset."""
    ds_key = (dataset_id or "default").strip()
    ds_info = _get_dataset_identity(ds_key)
    if ds_info and ds_info.get("pipeline_type") == "live":
        return None  # live schemas must remain DB-backed
    if config.USE_NEURAL_MODELS:
        require_models()
    if ds_key in _recommenders:
        return _recommenders[ds_key]
    if ds_key in ("default", "public") and rec is not None:
        return rec
    reload_engine_from_postgres(dataset_id=ds_key)
    if ds_key in ("default", "public"):
        return _recommenders.get(ds_key) or rec
    return _recommenders.get(ds_key)


def reload_engine_from_postgres(dataset_id: str = "default"):
    """Build the live search engine from PostgreSQL for a specific dataset, reusing stored texts and vectors.
    Uses stale-while-rebuild: builds in local memory without holding _reload_lock,
    acquiring lock only for the instantaneous reference swap so active traffic is never blocked.
    """
    global rec, articles, _recommenders
    ds_key = (dataset_id or "default").strip()
    invalidate_dataset_runtime(ds_key)
    if config.USE_NEURAL_MODELS and model_status()["state"] != "ready":
        return
    try:
        with SessionLocal() as db:
            ds_info = _get_dataset_identity(ds_key)
            if ds_info and ds_info.get("pipeline_type") == "live":
                print(f"[READY] Live dataset '{ds_key}' uses PostgreSQL HNSW/GIN; no in-memory engine built.")
                return
            schema = resolve_schema(db, ds_key)
            set_search_path(db, schema)
            if ArticleRepository.count_articles(db) == 0:
                print(f"[INFO] Dataset '{ds_key}' ({schema}) articles table is empty.")
                with _reload_lock:
                    if ds_key in ("default", "public"):
                        articles, rec = pd.DataFrame(), None
                    _recommenders.pop(ds_key, None)
                return

            arts = db.query(Article).order_by(Article.date.desc().nulls_last()).all()
            df_db = pd.DataFrame(ArticleRepository.corpus_rows(arts, camel_keys=True))
            df_db["date"] = pd.to_datetime(df_db["date"], utc=True, errors="coerce")
            dim = config.EMBEDDING_DIM
            vectors = np.asarray(
                [a.embedding if a.embedding is not None else [0.0] * dim for a in arts],
                dtype=np.float32,
            )

            # Heavy index & semantic builds happen completely outside the global lock
            new_rec = Recommender(df_db, vectors=vectors, use_disk_cache=False)
            
            with _reload_lock:
                _recommenders[ds_key] = new_rec
                if ds_key in ("default", "public"):
                    rec, articles = new_rec, new_rec.articles  # instant reference swap
            print(f"[READY] Engine initialized for dataset '{ds_key}' ({schema}): {len(new_rec.articles)} articles.")
    except Exception as e:
        print(f"[DB Warning] Could not load dataset '{ds_key}' from PostgreSQL: {e}")
        with _reload_lock:
            if ds_key in ("default", "public") and rec is None:
                articles, rec = pd.DataFrame(), None


# ─── Pydantic request/response models ──────────────────────────────────────
class RecommendRequest(BaseModel):
    query: Optional[str] = None
    article_id: Optional[str] = None
    dataset: Optional[str] = "default"
    top_k: int = config.TOP_K
    method: str = "hybrid+rerank"
    use_boosts: bool = True
    diversify: bool = True
    calibrate: bool = True
    year: Optional[int] = Field(None, ge=1900, le=2200)
    # V2 is the sole active engine profile across live and precomputed pipelines.
    algorithm: Literal['v2'] = 'v2'
    fresh_live_run: bool = False
    section: Optional[str] = None
    subsection: Optional[str] = None
    date_from: Optional[date_type] = None
    date_to: Optional[date_type] = None
    result_sort: Literal["relevance", "newest", "oldest"] = "relevance"
    model_version: Optional[str] = "384d"
    candidate_strategy: Optional[str] = "quota"
    # UI-facing retrieval mode.  Mapped to candidate_strategy so older clients keep
    # working; an explicit candidate_strategy always wins when both are supplied.
    retrieval_mode: Optional[Literal["hybrid", "dense_only", "lexical_only"]] = None
    as_of: Optional[datetime] = None
    # Live entity intelligence (article path only).  ``None`` means "use the
    # deployment default", so an old request is byte-identical to the baseline.
    use_entity_ranking: Optional[bool] = None
    entity_strength: float = Field(1.0, ge=0.0, le=1.0)
    # Experimental 5-class relationship ranker (research-only, default OFF).
    use_experimental_ranker: Optional[bool] = None
    experimental_influence: Optional[float] = Field(None, ge=0.0, le=config.LIVE_L2_MAX_INFLUENCE)
    experimental_shadow: Optional[bool] = None


# ─── Helpers ─────────────────────────────────────────────────────────────────
def _clean_str(val) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def _clean_float(val, default: float = 0.0) -> float:
    try:
        if val is None or pd.isna(val) or math.isnan(float(val)):
            return default
        return round(float(val), 4)
    except (TypeError, ValueError):
        return default


def _date_range(date_from, date_to, zone):
    """Convert inclusive calendar filters into a half-open timestamp range."""
    if date_from and date_to and date_from > date_to:
        raise HTTPException(status_code=400, detail="date_from must be on or before date_to.")
    start = datetime.combine(date_from, datetime_time.min, tzinfo=zone) if date_from else None
    end = datetime.combine(date_to + timedelta(days=1), datetime_time.min, tzinfo=zone) if date_to else None
    return start, end


def _sort_search_payload(payload: dict, result_sort: str) -> dict:
    """Optionally reorder only the bounded relevant result set; retain relevance ranks."""
    payload["result_sort"] = result_sort
    payload["result_sort_scope"] = "bounded_relevant_candidates"
    if result_sort == "relevance":
        return payload

    def date_key(item):
        raw = (item.get("article") or {}).get("date")
        if not raw:
            return float("-inf") if result_sort == "newest" else float("inf")
        try:
            return pd.to_datetime(raw, utc=True).timestamp()
        except Exception:
            return float("-inf") if result_sort == "newest" else float("inf")

    payload["recommendations"] = sorted(
        payload.get("recommendations") or [],
        key=lambda item: (date_key(item), str((item.get("article") or {}).get("id", ""))),
        reverse=result_sort == "newest",
    )
    payload.setdefault("notes", []).append(
        f"Displayed {result_sort} within the bounded relevance candidate set; rank fields retain relevance order."
    )
    return payload


def _article_dict(a: dict) -> dict:
    """Serialise one article dict to a safe JSON-able dict with no NaNs."""
    return {
        "id":         _clean_str(a.get("id")),
        "title":      _clean_str(a.get("title")),
        "snippet":    _clean_str(a.get("snippet") or a.get("description")),
        "section":    _clean_str(a.get("section")),
        "subsection": _clean_str(a.get("subsection")),
        "date":       _clean_str(a.get("date")),
        "url":        _clean_str(a.get("url")),
        "image":      _clean_str(a.get("image")),
        "is_live":    bool(a.get("is_live", False)),
        # When the article was ingested (its "upload" time), so the reader feed
        # can show how fresh each recommendation is.
        "created_at": _clean_str(a.get("created_at")),
    }


# ─── Graceful degradation (technique 4) ─────────────────────────────────────
# Thin related lists are filled by a SEPARATE "Trending in <section>" block, never
# by padding the related list. Fallback items carry no score, confidence, reason or
# evidence, so nothing downstream can mistake popularity for relevance.
_fallback_stats = {"requests": 0, "triggered": 0, "items": 0}


def _fallback_block(source_art, shown_ids, dataset="default") -> Optional[dict]:
    """
    Popular stories in the source's own section, around the source's own date.

    ``source_art`` is the ORM row, so the date is a real timestamp (the serialised
    dict only carries a display string). Model-free: one indexed query, no reranker,
    no embeddings. Returns None when the section is unknown or nothing qualifies.
    """
    section = (getattr(source_art, "section", "") or "").strip()
    if not section:
        return None
    window = config.fallback_window_days(section)
    try:
        with SessionLocal() as db:
            set_search_path(db, resolve_schema(db, dataset))
            rows = ArticleRepository.get_trending_in_section(
                db,
                section,
                exclude_ids=[str(getattr(source_art, "id", ""))] + [str(i) for i in shown_ids],
                ref_date=getattr(source_art, "date", None),
                window_days=window,
                limit=config.FALLBACK_LIMIT,
            )
            items = [
                {
                    **_article_dict(a.to_dict()),
                    "type": "fallback",
                    "pageViews": int(a.page_views or 0),
                }
                for a in rows
            ]
    except Exception as e:
        print(f"[Fallback] lookup failed: {e}")
        return None
    if not items:
        return None
    return {
        "heading": f"Trending in {section.replace('-', ' ').replace('_', ' ').title()}",
        "note": ("Popular in this section around the same dates. Not directly matched "
                 "to this story, and not counted as related reading."),
        "type": "fallback",
        "count": len(items),
        "window_days": round(window, 1),
        "items": items,
    }


def _attach_fallback(payload: dict, source_art, shown_ids) -> dict:
    """Count one article-to-article request; attach the fallback block only when thin."""
    _fallback_stats["requests"] += 1
    if len(payload.get("recommendations") or []) >= config.FALLBACK_MIN_RELATED:
        return payload
    block = _fallback_block(source_art, shown_ids, payload.get("dataset") or "default")
    if not block:
        return payload
    payload["fallback"] = block
    _fallback_stats["triggered"] += 1
    _fallback_stats["items"] += block["count"]
    print(f"[Fallback] {block['heading']!r} related={len(payload.get('recommendations') or [])} "
          f"window={block['window_days']}d items={block['count']}")
    return payload


def _result_json(result, method: str, active_rec=None) -> dict:
    is_gpu = bool(getattr(getattr(active_rec, "reranker", None), "last_used_remote", False))
    engine_desc = active_rec.engine_summary if active_rec else "PostgreSQL Engine"
    
    return {
        "method":         method,
        "engine":         engine_desc,
        "device":         "Remote Cloud GPU" if is_gpu else "Local CPU",
        "is_gpu":         is_gpu,
        # "postgresql" recommendations are served from the precomputed table (see
        # /api/recommend); anything that reaches here was computed live in memory.
        "source":         "live",
        "candidate_strategy": getattr(result, "candidate_strategy", "quota"),
        "low_confidence": bool(result.low_confidence),
        "best_relevance": _clean_float(result.best_relevance),
        "timings":        getattr(result, "timings", {}),
        "notes":          list(result.notes) if result.notes else [],
        "recommendations": [
            {
                "article": _article_dict(r.article),
                "score":   _clean_float(getattr(r, "calibrated_score", r.score)),
                # Relevance after boosts, before calibration: the value the ordering
                # used. Kept separately so `score` (confidence) is never confused
                # with the boosted relevance that produced the rank.
                "boosted_score": _clean_float(getattr(r, "boosted_score", 0.0)),
                "confidence_band": getattr(r, "confidence_band", "MEDIUM"),
                "margin": _clean_float(getattr(r, "margin", 0.0)),
                "agreement_count": getattr(r, "agreement_count", 1),
                "rank": getattr(r, "rank", idx + 1),
                "rank_raw": getattr(r, "rank_raw", idx + 1),
                "reason":  _clean_str(r.reason),
            }
            for idx, r in enumerate(result.recommendations)
        ],
    }


# ─── API Routes ──────────────────────────────────────────────────────────────

@app.get("/api/database-config")
def database_config():
    from db.connection import cached_engine
    return {"split": cached_engine is not None}


@app.get("/api/connection-health")
def connection_health():
    """Probe PostgreSQL without resolving a dataset or loading its corpus."""
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        from db.connection import cached_store_id
        return {"connected": True, "cached_store_id": cached_store_id()}
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable.")


@app.get("/api/status")
def status(pipeline: str = Query("384d"), dataset: str = Query("default")):
    """Engine health-check + metadata directly from PostgreSQL."""
    with SessionLocal() as db:
        identity = DatasetRepository.get_dataset_identity(db, dataset)
        if not identity and dataset != "default":
            raise HTTPException(status_code=404, detail="Dataset not found.")
        if identity:
            set_search_path(db, identity["schema_name"])
            total = ArticleRepository.count_articles(db)
            secs = ArticleRepository.get_sections(db)
            ds_info = DatasetRepository.get_dataset(db, dataset)
        else:
            total, secs, ds_info = 0, [], None
    ds_key = (dataset or "default").strip()
    active_rec = _recommenders.get(ds_key) or rec
    return {
        "engine": active_rec.engine_summary if (active_rec and total > 0) else "PostgreSQL Industrial Engine (HNSW + GIN FTS)",
        "pipeline": "384d",
        "dataset": dataset,
        "dataset_info": ds_info,
        "total_articles": total,
        "database_empty": total == 0,
        "live_search_cache": getattr(app.state, "live_search_cache", {"state": "not_checked"}),
        "methods":        METHODS,
        "sections":       secs,
        "notes":          active_rec.notes if (active_rec and total > 0) else ["Database is active; industrial hybrid search ready."],
        "config": {
            "top_k":        config.TOP_K,
            "n_retrieve":   config.N_RETRIEVE,
            "n_candidates": config.N_CANDIDATES,
            "mmr_lambda":   config.MMR_LAMBDA,
            "use_neural":   config.USE_NEURAL_MODELS,
        },
        "fallback": {
            "min_related": config.FALLBACK_MIN_RELATED,
            "limit":       config.FALLBACK_LIMIT,
            "requests":    _fallback_stats["requests"],
            "triggered":   _fallback_stats["triggered"],
            "items_served": _fallback_stats["items"],
            "rate":        (round(_fallback_stats["triggered"] / _fallback_stats["requests"], 4)
                            if _fallback_stats["requests"] else None),
        },
    }


@app.get("/api/live/features")
def live_features(dataset: str = Query("default")):
    """Capabilities for the Live Lab: entity switches, ranker readiness, extraction stats."""
    from src.experimental_ranker import get_ranker
    from src.entities import get_entity_extractor

    ranker = get_ranker()
    payload = {
        "entity": {
            "extraction_enabled": config.LIVE_ENTITY_EXTRACTION_ENABLED,
            "ranking_enabled": config.LIVE_ENTITY_RANKING_ENABLED,
            "model": config.GLINER_MODEL,
            "revision": config.GLINER_REVISION,
            "threshold": config.GLINER_THRESHOLD,
            "labels": list(config.GLINER_LABELS),
            "extraction_version": config.ENTITY_EXTRACTION_VERSION,
            "max_boost": config.LIVE_ENTITY_MAX_BOOST,
            "max_penalty": config.LIVE_ENTITY_MAX_PENALTY,
            "client": get_entity_extractor().status(),
        },
        "experimental_ranker": ranker.status(),
        "workers": {
            "live_configured": bool(config.LIVE_MODEL_URL),
            "precompute_configured": bool(config.PRECOMPUTE_MODEL_URL),
        },
    }
    if dataset and dataset != "default":
        try:
            with SessionLocal() as db:
                identity = DatasetRepository.get_dataset_identity(db, dataset)
                if identity and identity.get("pipeline_type") == "live":
                    set_search_path(db, identity["schema_name"])
                    from db.entities import entity_stats
                    payload["entity_stats"] = entity_stats(db)
        except Exception as exc:  # noqa: BLE001 - diagnostics must not fail the page
            payload["entity_stats"] = {"error": type(exc).__name__}
    return payload


@app.get("/api/articles")
def get_articles(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    section: str = Query(""),
    subsection: str = Query(""),
    sort: str = Query("date"),
    pipeline: str = Query("384d"),
    search: str = Query(""),
    title: str = Query(""),
    year: Optional[int] = Query(None, ge=1900, le=2200),
    date_from: Optional[date_type] = Query(None),
    date_to: Optional[date_type] = Query(None),
    dataset: str = Query("default"),
):
    """Return a paginated list of articles from PostgreSQL."""
    m_ver = pipeline.lower()
    search_term = search.strip() if search else None
    identity = _get_dataset_identity(dataset)
    if not identity:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        with SessionLocal() as db:
            schema = identity["schema_name"]
            set_search_path(db, schema)
            live_archive = identity["pipeline_type"] == "live"
            year_zone = LIVE_PUBLICATION_ZONE if live_archive else timezone.utc
            range_start, range_end = _date_range(date_from, date_to, year_zone)
            if live_archive:
                db.execute(text("SET LOCAL TIME ZONE 'Asia/Kolkata'"))
            total = ArticleRepository.count_articles(
                db, model_version=m_ver, section=section or None, subsection=subsection or None,
                search=search_term, year=year, title=title.strip(),
                date_from=range_start, date_to=range_end, year_zone=year_zone,
            )
            if total == 0:
                return {
                    "total": 0,
                    "page": page,
                    "per_page": per_page,
                    "articles": [],
                    "database_empty": True,
                    "pipeline": m_ver,
                    "dataset": dataset,
                }
            start = (page - 1) * per_page
            if sort == "confidence" and identity["pipeline_type"] == "cached":
                arts = ArticleRepository.list_articles_ranked_by_confidence(
                    db, limit=per_page, offset=start, section=section or None, model_version=m_ver,
                    subsection=subsection or None, search=search_term, year=year, title=title.strip(),
                    date_from=range_start, date_to=range_end, year_zone=year_zone,
                )
            else:
                arts = ArticleRepository.list_articles(
                    db, limit=per_page, offset=start, section=section or None,
                    subsection=subsection or None, search=search_term, model_version=m_ver, year=year,
                    title=title.strip(), random_order=(sort == "random"),
                    sort="oldest" if sort == "oldest" else "newest",
                    date_from=range_start, date_to=range_end, year_zone=year_zone,
                )
            return {
                "total": total,
                "page": page,
                "per_page": per_page,
                "articles": [a.to_dict() for a in arts],
                "database_empty": False,
                "pipeline": m_ver,
                "dataset": dataset,
            }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error listing articles: {e}")
        return {"total": 0, "page": page, "per_page": per_page, "articles": [], "error": str(e), "pipeline": m_ver, "dataset": dataset}


@app.get("/api/articles/years")
def article_years(pipeline: str = Query("384d"), dataset: str = Query("default")):
    """Archive years for a dataset. Kept separate so the reader can filter before loading stories."""
    identity = _get_dataset_identity(dataset)
    if not identity:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        with SessionLocal() as db:
            schema = identity["schema_name"]
            set_search_path(db, schema)
            zone = LIVE_PUBLICATION_ZONE.key if identity["pipeline_type"] == "live" else "UTC"
            return {"years": ArticleRepository.article_years(db, zone), "pipeline": pipeline.lower(), "dataset": dataset}
    except Exception as e:
        return {"years": [], "pipeline": pipeline.lower(), "dataset": dataset, "error": str(e)}


@app.get("/api/articles/trending")
def trending(n: int = Query(6, ge=1, le=20), pipeline: str = Query("384d"), dataset: str = Query("default")):
    """Return top-N most recent articles directly from PostgreSQL."""
    m_ver = pipeline.lower()
    try:
        with SessionLocal() as db:
            schema = resolve_schema(db, dataset)
            set_search_path(db, schema)
            arts = ArticleRepository.list_articles(db, limit=n, model_version=m_ver)
            return {"articles": [a.to_dict() for a in arts], "pipeline": m_ver, "dataset": dataset}
    except Exception as e:
        return {"articles": [], "pipeline": m_ver, "dataset": dataset}


@app.get("/api/articles/{article_id}")
def get_article(article_id: str, pipeline: str = Query("384d"), dataset: str = Query("default")):
    """Fetch a single article by ID directly from PostgreSQL."""
    try:
        with SessionLocal() as db:
            schema = resolve_schema(db, dataset)
            set_search_path(db, schema)
            art = ArticleRepository.get_article(db, str(article_id))
            if not art:
                raise HTTPException(status_code=404, detail="Article not found")
            return art.to_dict()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _live_feature_settings(body: "RecommendRequest") -> dict:
    """Resolve requested vs effective Live feature switches.

    ``None`` on a request means "deployment default".  An explicit ``False`` is
    always honoured, even when the deployment default is ON.
    """
    entity_requested = (config.LIVE_ENTITY_RANKING_ENABLED
                        if body.use_entity_ranking is None else bool(body.use_entity_ranking))
    l2_requested = (config.LIVE_L2_ENABLED
                    if body.use_experimental_ranker is None else bool(body.use_experimental_ranker))
    influence = (config.LIVE_L2_DEFAULT_INFLUENCE
                 if body.experimental_influence is None else float(body.experimental_influence))
    influence = max(0.0, min(float(config.LIVE_L2_MAX_INFLUENCE), influence))
    shadow = (config.LIVE_L2_DEFAULT_SHADOW
              if body.experimental_shadow is None else bool(body.experimental_shadow))
    return {
        "entity_requested": bool(entity_requested),
        "entity_strength": max(0.0, min(1.0, float(body.entity_strength))),
        "l2_requested": bool(l2_requested),
        "l2_influence": influence,
        "l2_shadow": bool(shadow),
    }


def _live_cache_feature_token(settings: dict) -> str:
    """Stable cache identity for feature switches and model versions."""
    l2_sha = ""
    if settings["l2_requested"]:
        from src.experimental_ranker import get_ranker
        l2_sha = get_ranker().artifact_sha256 or "missing"
    return repr((
        config.ENTITY_EXTRACTION_VERSION,
        settings["entity_requested"], round(settings["entity_strength"], 4),
        settings["l2_requested"], round(settings["l2_influence"], 4), settings["l2_shadow"],
        config.GLINER_MODEL, config.GLINER_REVISION, l2_sha,
    ))


def _compute_live_article_recommendations(db, body: RecommendRequest, source_art, started) -> dict:
    """No-model article-to-article live ranking: retrieval -> eligibility -> freshness -> MMR."""
    stages = {}
    last = started

    def mark_stage(name):
        nonlocal last
        now = time.perf_counter()
        stages[name] = round((now - last) * 1000, 3)
        last = now

    mark_stage("source_lookup")
    source = source_art.to_dict(include_embedding=True)
    source.update({
        "date": source_art.date, "story_identifiers": source_art.story_identifiers or [],
        "story_terms_list": source_art.story_terms or [],
        "story_election_years": source_art.story_election_years or [],
    })
    mark_stage("source_preparation")
    retrieval_start = time.perf_counter()
    requested_strategy = (body.candidate_strategy or "quota").lower()
    if body.retrieval_mode and (body.candidate_strategy in (None, "quota")):
        requested_strategy = {"hybrid": "quota", "dense_only": "dense_only",
                              "lexical_only": "lexical_only"}[body.retrieval_mode]
    dense_only = requested_strategy == "dense_only"
    lexical_only = requested_strategy == "lexical_only"
    candidates = ArticleRepository.retrieve_live_story_candidates(
        db, embedding=None if lexical_only else source_art.embedding,
        story_terms=[] if dense_only else (source_art.story_terms or []),
        story_identifiers=[] if dense_only else (source_art.story_identifiers or []),
        source_id=None if dense_only else str(source_art.id),
        section=body.section, branch_limit=getattr(config, "LIVE_BRANCH_LIMIT", 50),
        final_limit=getattr(config, "LIVE_CANDIDATE_LIMIT", 80), mark_stage=mark_stage,
        focus_lexical=True, year=body.year,
    )
    vector_strategies = sorted({
        str(c.get("vector_strategy")) for c in candidates
        if c.get("vector_strategy") and c.get("vector_strategy") != "none"
    })
    from src.duplicates import distinct_candidates
    candidates = list(distinct_candidates(source, candidates, lambda row: row))
    mark_stage("candidate_merge_and_load")
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
    as_of = body.as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)

    eligible = []
    broader = []
    eligibility_rejections: Dict[str, int] = {}
    source_terms = set(source["story_terms_list"])
    for cand in candidates:
        if str(cand["id"]) == str(source_art.id):
            continue
        cand_date = cand.get("date")
        if cand_date and cand_date.tzinfo is None:
            cand_date = cand_date.replace(tzinfo=timezone.utc)
        if cand_date and cand_date > as_of:
            eligibility_rejections["published after as_of"] = eligibility_rejections.get("published after as_of", 0) + 1
            continue
        match = classify_story_match(
            source, cand, float(cand.get("dense_score") or 0.0),
            float(cand.get("lexical_score") or 0.0), bool(cand.get("linked")),
            lexical_only=lexical_only,
        )
        if not match["eligible"]:
            # Keep exact case/election matching strict. For ordinary reporting,
            # independent semantic and subject evidence can support further reading.
            overlap = source_terms.intersection(cand.get("story_terms_list") or [])
            dense = float(cand.get("dense_score") or 0)
            lexical = float(cand.get("lexical_score") or 0)
            if (not source["story_identifiers"] and not source["story_election_years"]
                    and overlap and ((dense >= 0.72) or (lexical_only and lexical > 0))):
                cand["qualification"] = {
                    "class": "broader_topic", "strength": dense if not lexical_only else min(1.0, lexical / (lexical + 0.15)),
                    "reason": "Similar coverage sharing story terms: " + ", ".join(sorted(overlap)[:5]),
                }
                broader.append(cand)
            else:
                reason_key = match.get("reason", "insufficient")
                eligibility_rejections[reason_key] = eligibility_rejections.get(reason_key, 0) + 1
            continue
        cand["qualification"] = match
        eligible.append(cand)

    shortage = max(0, body.top_k - len(eligible))
    if shortage:
        broader.sort(key=lambda c: (-c["dense_score"], -c["rrf_score"], c["id"]))
        eligible.extend(broader[:shortage])
    mark_stage("eligibility")
    max_views = max([source_art.page_views or 0] + [c.get("page_views") or 0 for c in eligible])
    max_date = max((c["date"] for c in eligible if c.get("date")), default=as_of)
    for cand in eligible:
        match = cand["qualification"]
        direct = match["class"] == "direct_development"
        dense = max(0.0, float(cand.get("dense_score") or 0.0))
        lexical = max(0.0, float(cand.get("lexical_score") or 0.0))
        bm25_raw = cand.get("bm25_raw")
        self_bm25 = cand.get("self_bm25")
        if bm25_raw is not None:
            lex_norm = min(1.0, float(bm25_raw) / max(float(self_bm25), 1e-6)) if self_bm25 else (float(bm25_raw) / (float(bm25_raw) + 4.0))
        else:
            lex_norm = lexical / (lexical + 0.10) if lexical > 0.0 else 0.0
        cand["lexical_norm"] = lex_norm
        if direct:
            lex_contrib = 0.04 * lex_norm
            base = 0.70 + 0.16 * match["strength"] + 0.07 * dense + lex_contrib
        elif match["class"] == "related_feature":
            if lexical_only:
                lex_contrib = 0.60 * lex_norm
                base = 0.30 + lex_contrib
            else:
                lex_contrib = 0.05 * lex_norm
                base = 0.30 + 0.65 * dense + lex_contrib
        elif match["class"] == "broader_topic":
            lex_contrib = 0.05 * lex_norm
            base = 0.20 + 0.25 * dense + lex_contrib
        else:
            lex_contrib = 0.04 * lex_norm
            base = 0.40 + 0.16 * match["strength"] + 0.07 * dense + lex_contrib
        cand["lexical_contribution"] = lex_contrib
        cand["relevance"] = min(0.99, base)
        cand["final_score"] = base
        cand["freshness"] = 1.0
        cand["domain_boosts"] = {}
    mark_stage("scoring_and_freshness")
    if body.use_boosts and eligible:
        for cand in eligible:
            # Measure archive freshness against the newest eligible result.
            # A multi-year scale separates older coverage without overwhelming relevance.
            freshness = 1.0
            if cand.get("date"):
                age_days = (max_date - cand["date"]).total_seconds() / 86400
                freshness += (config.RECENCY_MAX_BOOST_MULT - 1) * 0.5 ** (age_days / config.LIVE_ARCHIVE_HALF_LIFE_DAYS)
            parts = boost_parts(source, cand, max_views, max_date, recency_multiplier=freshness)
            cand["domain_boosts"] = parts
            cand["freshness"] = parts["recency"]
            cand["final_score"] = cand["final_score"] * parts["domain_multiplier"] + parts["agreement_adjustment"]
        mark_stage("metadata_boosts")

    # ── Live entity intelligence (read-only; never extracts on a request) ──
    feature_settings = _live_feature_settings(body)
    entity_runtime = {
        "requested": feature_settings["entity_requested"],
        "enabled": False,
        "status": "disabled" if not feature_settings["entity_requested"] else "pending",
        "source_entity_count": None,
        "candidate_coverage": None,
        "adjustments": 0,
        "reason": None,
    }
    l2_runtime = {
        "requested": feature_settings["l2_requested"],
        "ready": False,
        "status": "disabled" if not feature_settings["l2_requested"] else "pending",
        "mode": "off",
        "influence": feature_settings["l2_influence"],
        "shadow": feature_settings["l2_shadow"],
        "reason": None,
        "artifact_sha256": None,
        "features_ms": None,
        "predict_ms": None,
        "probs": None,
        "utilities": None,
    }
    source_entities: list[dict] = []
    entity_map: dict[str, list[dict]] = {}
    entity_ms = 0.0
    l2_ms = 0.0
    need_entities = feature_settings["entity_requested"] or feature_settings["l2_requested"]
    if need_entities and eligible:
        t_entity = time.perf_counter()
        try:
            from db.entities import bulk_get_entities
            entity_map = bulk_get_entities(
                db, [str(source_art.id)] + [str(c["id"]) for c in eligible])
            source_entities = entity_map.get(str(source_art.id), [])
        except Exception as exc:  # noqa: BLE001 - storage is an optional feature
            entity_runtime["status"] = "unavailable"
            l2_runtime["status"] = "unavailable"
            entity_runtime["reason"] = f"entity storage unavailable ({type(exc).__name__})"
            l2_runtime["reason"] = entity_runtime["reason"]
        entity_ms += (time.perf_counter() - t_entity) * 1000
        if entity_map:
            covered = sum(1 for c in eligible if entity_map.get(str(c["id"])))
            entity_runtime["source_entity_count"] = len(source_entities)
            entity_runtime["candidate_coverage"] = round(covered / max(1, len(eligible)), 4)

    # Baseline ordering before any optional adjustment, retained for evidence.
    baseline_order = sorted(range(len(eligible)), key=lambda i: (
        eligible[i]["qualification"]["class"] == "broader_topic",
        -eligible[i]["final_score"], eligible[i]["id"]))
    baseline_rank = {int(i): r + 1 for r, i in enumerate(baseline_order)}
    baseline_scores = {str(c["id"]): round(float(c["final_score"]), 6) for c in eligible}

    if feature_settings["entity_requested"] and eligible:
        from src.live_features import entity_adjustment
        t_entity = time.perf_counter()
        applied = 0
        for cand in eligible:
            if entity_map:
                adj = entity_adjustment(
                    source_entities, entity_map.get(str(cand["id"]), []),
                    strength=feature_settings["entity_strength"])
            else:
                adj = {
                    "applied": False, "multiplier": 1.0,
                    "reason": entity_runtime["reason"] or "entity data missing",
                    "shared": [], "shared_count": 0, "conflicting_labels": [],
                }
            cand["entity_adjustment"] = adj
            if adj.get("applied"):
                cand["final_score"] = float(cand["final_score"]) * float(adj["multiplier"])
                applied += 1
        entity_ms += (time.perf_counter() - t_entity) * 1000
        entity_runtime["adjustments"] = applied
        if entity_runtime["status"] != "unavailable":
            if not source_entities:
                entity_runtime["status"] = "no_source_entities"
                entity_runtime["reason"] = (
                    "Source article has no extracted entities; entity ranking stays off. "
                    "Run the entity backfill to enable it.")
            elif applied:
                entity_runtime["status"] = "active"
                entity_runtime["enabled"] = True
            else:
                entity_runtime["status"] = "no_overlap"
                entity_runtime["reason"] = "No candidate shared an entity; scores are unchanged."
    mark_stage("entity_ranking")

    # ── Experimental 5-class relationship ranker (research-only, shadow-first) ──
    if feature_settings["l2_requested"]:
        from src.experimental_ranker import apply_shadow, blend_scores, get_ranker, predict_proba, utility
        from src.live_features import build_feature_rows

        ranker = get_ranker()
        l2_runtime["ready"] = bool(ranker.ready)
        l2_runtime["artifact_sha256"] = ranker.artifact_sha256 or None
        l2_runtime["status"] = "ready" if ranker.ready else "not_ready"
        l2_runtime["reason"] = ranker.reason or None
        if ranker.ready and eligible and source_entities and entity_runtime["status"] != "unavailable":
            from db.entities import bulk_get_entity_corpus_df
            from db.live_bm25 import load_idf_lookup
            from src.live_features import check_feature_parity, tokens as l2_tokens

            t_l2 = time.perf_counter()
            all_words: set[str] = l2_tokens(
                f"{source.get('title') or ''}. {source.get('description') or ''}"
            )
            all_entity_keys: set[str] = {str(e.get("entity_key") or "") for e in source_entities}
            for cand in eligible:
                all_words |= l2_tokens(f"{cand.get('title') or ''}. {cand.get('description') or ''}")
                for ent in entity_map.get(str(cand["id"]), []):
                    all_entity_keys.add(str(ent.get("entity_key") or ""))
            idf_lookup, bm25_corpus_n = load_idf_lookup(db, terms=all_words)
            entity_df, entity_corpus_n = bulk_get_entity_corpus_df(db, sorted(all_entity_keys))
            effective_corpus_n = bm25_corpus_n or entity_corpus_n
            parity_ok, parity_reason = check_feature_parity(
                eligible, idf_lookup=idf_lookup, entity_df=entity_df, corpus_n=effective_corpus_n
            )
            if not parity_ok:
                l2_runtime["status"] = "incompatible_features"
                l2_runtime["mode"] = "off"
                l2_runtime["reason"] = parity_reason
                l2_ms += (time.perf_counter() - t_l2) * 1000
            else:
                rows = build_feature_rows(
                    source, eligible, source_entities,
                    {str(c["id"]): entity_map.get(str(c["id"]), []) for c in eligible},
                    columns=ranker.columns,
                    idf_lookup=idf_lookup,
                    entity_df=entity_df,
                    corpus_n=effective_corpus_n,
                )
                features_ms = (time.perf_counter() - t_l2) * 1000
                t_predict = time.perf_counter()
                probs = predict_proba(rows, ranker)
                predict_ms = (time.perf_counter() - t_predict) * 1000
                l2_runtime["features_ms"] = round(features_ms, 3)
                l2_runtime["predict_ms"] = round(predict_ms, 3)
                if probs.size == 0:
                    l2_runtime["status"] = "not_ready"
                    l2_runtime["reason"] = "Ranker returned no probabilities; baseline used."
                else:
                    utilities = utility(probs)
                    l2_runtime["probs"] = probs
                    l2_runtime["utilities"] = utilities
                    if feature_settings["l2_shadow"]:
                        l2_runtime["mode"] = "shadow"
                        l2_runtime["status"] = "shadow"
                        l2_runtime["shadow_result"] = apply_shadow(
                            np.asarray([c["final_score"] for c in eligible]), probs)
                    elif feature_settings["l2_influence"] <= 0.0:
                        l2_runtime["mode"] = "off"
                        l2_runtime["status"] = "off"
                        l2_runtime["reason"] = "Influence is 0%; baseline ordering is unchanged."
                    else:
                        base_scores = np.asarray(
                            [float(c["final_score"]) for c in eligible], dtype=np.float32)
                        blended, blend_info = blend_scores(
                            base_scores, probs, feature_settings["l2_influence"])
                        if blend_info.get("applied"):
                            for i, cand in enumerate(eligible):
                                cand["l2_utility"] = float(utilities[i])
                                cand["l2_probabilities"] = [round(float(x), 6) for x in probs[i]]
                                cand["l2_applied"] = True
                                cand["final_score"] = float(blended[i])
                            l2_runtime["mode"] = "active"
                            l2_runtime["status"] = "active"
                        else:
                            l2_runtime["mode"] = "off"
                            l2_runtime["status"] = "off"
                l2_ms += (time.perf_counter() - t_l2) * 1000
        elif ranker.ready:
            if not eligible:
                l2_runtime["status"] = "no_candidates"
            elif not source_entities:
                l2_runtime["status"] = "no_source_entities"
                l2_runtime["reason"] = (
                    "Source article has no extracted entities; experimental ranker stays off.")
            elif entity_runtime["status"] == "unavailable":
                l2_runtime["status"] = "unavailable"
            else:
                l2_runtime["status"] = "not_ready"
    mark_stage("experimental_ranker")

    def presentation_order(i):
        cand = eligible[i]
        return cand["qualification"]["class"] == "broader_topic", -cand["final_score"], cand["id"]

    raw_order = sorted(range(len(eligible)), key=presentation_order)
    raw_rank = {i: rank + 1 for rank, i in enumerate(raw_order)}
    mark_stage("ranking")
    if body.diversify and len(eligible) > 1:
        vector_rows = []
        for cand in eligible:
            value = cand.get("embedding")
            arr = np.asarray(value if value is not None else [], dtype=np.float32).reshape(-1)
            vector_rows.append(arr if arr.size == config.EMBEDDING_DIM else np.zeros(config.EMBEDDING_DIM, dtype=np.float32))
        vectors = np.vstack(vector_rows)
        sim = vectors @ vectors.T
        order = mmr([c["final_score"] for c in eligible], sim, body.top_k,
                    config.MMR_LAMBDA, config.MMR_THETA)
        # Diversity chooses the set; present that set in relevance-score order.
        order = sorted(order, key=presentation_order)
        mark_stage("mmr")
    else:
        order = raw_order[:body.top_k]

    confidences = {}
    if body.calibrate and len(order):
        calibrator = ConfidenceCalibrator()
        for idx in order:
            cand = eligible[idx]
            relevance_in = cand["relevance"]
            if cand.get("entity_adjustment", {}).get("applied") or cand.get("l2_applied"):
                relevance_in = min(0.99, float(cand["final_score"]))
            confidences[idx] = calibrator.calibrate(
                relevance_in, agreement_count=min(2, len(cand["branches"])), max_signals=2)
        mark_stage("calibration")

    recs = []
    taxonomy_version = config.taxonomy_fingerprint()
    l2_probs = l2_runtime.get("probs")
    l2_utils = l2_runtime.get("utilities")
    from src.experimental_ranker import CLASS_LABELS as L2_LABELS
    for rank, idx in enumerate(order, start=1):
        idx = int(idx)
        cand = eligible[idx]
        conf = confidences.get(idx, {})
        displayed = conf["calibrated_prob"] if body.calibrate else round(cand["final_score"], 4)
        entity_adj = cand.get("entity_adjustment") or {
            "applied": False, "multiplier": 1.0, "shared": [], "shared_count": 0,
            "conflicting_labels": [], "reason": entity_runtime["status"],
        }
        l2_evidence = {
            "requested": l2_runtime["requested"],
            "ready": l2_runtime["ready"],
            "status": l2_runtime["status"],
            "mode": l2_runtime["mode"],
            "influence": l2_runtime["influence"],
            "shadow": l2_runtime["shadow"],
            "reason": l2_runtime["reason"],
            "artifact_sha256": l2_runtime["artifact_sha256"],
            "features_ms": l2_runtime["features_ms"],
            "predict_ms": l2_runtime["predict_ms"],
        }
        if l2_probs is not None and idx < len(l2_probs):
            row_probs = [round(float(x), 6) for x in l2_probs[idx]]
            l2_evidence.update({
                "probabilities": dict(zip(L2_LABELS, row_probs)),
                "probabilities_note": "Uncalibrated research output; not verified editorial labels.",
                "utility": round(float(l2_utils[idx]), 6) if l2_utils is not None else None,
                "predicted_class": L2_LABELS[int(np.argmax(l2_probs[idx]))],
                "baseline_score": baseline_scores.get(str(cand["id"])),
                "baseline_rank": baseline_rank.get(idx),
                "adjusted_rank": raw_rank[idx],
            })
        evidence = {
            "summary": cand["qualification"]["reason"],
            "qualification": cand["qualification"]["class"],
            "taxonomy": config.classify_section(cand.get("section"), cand.get("subsection")),
            "taxonomy_version": taxonomy_version,
            "domain_boosts": cand["domain_boosts"],
            "popularity_reference": {"scope": "bounded_candidate_pool_and_source", "max_views": max_views},
            "algorithm": body.algorithm,
            "lexical_method": cand.get("lexical_method", "ts_rank_cd"),
            "bm25_raw": cand.get("bm25_raw"),
            "shared_story_terms": sorted(source_terms.intersection(cand.get("story_terms_list") or [])),
            "qualification_keywords": cand["qualification"].get("shared_words", []),
            "focused_query_run": cand.get("focused_query_run"),
            "fusion_rrf": cand["rrf_score"],
            "retrieval_branches": cand["branches"],
            "freshness_reference_date": max_date.isoformat() if body.use_boosts else None,
            "baseline_rank": baseline_rank.get(idx),
            "baseline_score": baseline_scores.get(str(cand["id"])),
            "entity_adjustment": entity_adj,
            "shared_entities": entity_adj.get("shared", []),
            "conflicting_entity_labels": entity_adj.get("conflicting_labels", []),
            "experimental_ranker": l2_evidence,
            "score_breakdown": {
                "dense_absolute": round(float(cand.get("dense_score") or 0.0), 4),
                "lexical_absolute": round(float(cand.get("lexical_score") or 0.0), 4),
                "lexical_normalized": round(float(cand.get("lexical_norm") or 0.0), 4),
                "lexical_contribution": round(float(cand.get("lexical_contribution") or 0.0), 4),
                "identifier_overlap": round(float(cand.get("identifier_score") or 0.0), 4),
                "story_relevance": round(cand["relevance"], 4),
                "entity_multiplier": round(float(entity_adj.get("multiplier", 1.0)), 6),
                "l2_utility": (round(float(cand["l2_utility"]), 6)
                               if cand.get("l2_utility") is not None else None),
                "freshness": round(cand["freshness"], 4),
                "recency_multiplier": round(cand["freshness"], 4),
                "final": round(float(cand["final_score"]), 4),
            },
            "confidence": conf if body.calibrate else {"band": "RAW", "probability": displayed},
        }
        article = {k: cand.get(k) for k in ("id", "title", "description", "section", "subsection", "date", "url", "image")}
        recs.append({
            "article": article, "score": displayed, "boosted_score": round(float(cand["final_score"]), 4),
            "rerank_score": 0.0, "rank": rank, "rank_raw": raw_rank[idx],
            "baseline_rank": baseline_rank.get(idx),
            "entity": entity_adj, "l2": l2_evidence,
            "confidence_band": conf["band"] if body.calibrate else "RAW",
            "margin": conf.get("margin", 0.0), "agreement_count": min(2, len(cand["branches"])),
            "reason": json.dumps(evidence), "evidence": evidence,
        })

    fallback = None
    section = body.section or source_art.section
    if section and len(recs) < body.top_k:
        items = ArticleRepository.live_section_reading(
            db, section, exclude_ids=[source_art.id, *(r["article"]["id"] for r in recs)],
            limit=min(body.top_k - len(recs), config.LIVE_CANDIDATE_LIMIT), year=body.year, as_of=as_of,
            embedding=source_art.embedding,
        )
        if items:
            fallback = {
                "type": "fallback", "heading": f"More from {section}",
                "note": ("Popular section stories ordered by similarity to this article."
                         if source_art.embedding is not None else "Popular articles in this section."), "count": len(items),
                "items": [{"id": a.id, "title": a.title, "section": a.section, "url": a.url,
                           "date": a.date.astimezone(LIVE_PUBLICATION_ZONE).strftime("%d %b %Y"),
                           "pageViews": a.page_views or 0} for a in items],
            }
        mark_stage("section_reading")
    source_display = source_art.to_dict()
    direct_count = sum(r["evidence"]["qualification"] in {"direct_development", "related_feature"} for r in recs)
    mark_stage("evidence_and_response")
    total_ms = (last - started) * 1000
    entity_diagnostics = dict(entity_runtime)
    entity_diagnostics["version"] = config.ENTITY_EXTRACTION_VERSION
    l2_diagnostics = {k: v for k, v in l2_runtime.items()
                      if k not in {"probs", "utilities", "shadow_result"}}
    if l2_runtime.get("utilities") is not None and len(l2_runtime["utilities"]):
        l2_diagnostics["utility_min"] = round(float(np.min(l2_runtime["utilities"])), 6)
        l2_diagnostics["utility_max"] = round(float(np.max(l2_runtime["utilities"])), 6)
    notes = ["Zero-model live article path; eligibility is applied before freshness."]
    if entity_runtime["status"] != "disabled":
        notes.append(f"Entity ranking: {entity_runtime['status']}.")
    if l2_runtime["status"] != "disabled":
        notes.append(f"Experimental ranker: {l2_runtime['status']} "
                     "(uncalibrated research output; not verified editorial labels).")
    return {
        "algorithm": body.algorithm,
        "method": "live_story_hybrid", "effective_method": "live_story_hybrid",
        "candidate_strategy": (requested_strategy if requested_strategy in {"dense_only", "lexical_only"}
                               else "independent_story_branches"),
        "engine": "PostgreSQL Industrial Engine (adaptive KNN/HNSW + indexed story retrieval)",
        "device": "Database/CPU", "is_gpu": False, "source": "live", "dataset": body.dataset or "default",
        "source_article": source_display, "low_confidence": direct_count == 0,
        "best_relevance": recs[0]["boosted_score"] if recs else 0.0,
        "requested_settings": {
            "use_entity_ranking": body.use_entity_ranking,
            "entity_strength": body.entity_strength,
            "use_experimental_ranker": body.use_experimental_ranker,
            "experimental_influence": body.experimental_influence,
            "experimental_shadow": body.experimental_shadow,
            "retrieval_mode": body.retrieval_mode,
        },
        "effective_settings": {
            "use_entity_ranking": bool(entity_runtime["enabled"]),
            "entity_status": entity_runtime["status"],
            "entity_strength": feature_settings["entity_strength"],
            "use_experimental_ranker": l2_runtime["mode"] in {"active", "shadow"},
            "l2_status": l2_runtime["status"],
            "l2_mode": l2_runtime["mode"],
            "l2_influence": l2_runtime["influence"],
            "l2_shadow": l2_runtime["shadow"],
        },
        "timings": {"total_ms": round(total_ms, 2), "retrieval_ms": round(retrieval_ms, 2),
                    "query_embed_ms": 0.0, "dense_scan_ms": None, "rerank_ms": 0.0,
                    "entity_ms": round(entity_ms, 3), "l2_ms": round(l2_ms, 3),
                    "candidate_count": len(candidates), "eligible_count": len(eligible),
                    "algorithm": body.algorithm, "source": "postgresql_live_story", "stages_ms": stages},
        "notes": notes,
        "retrieval_diagnostics": {
            "candidate_ids": [c["id"] for c in candidates],
            "eligible_ids": [c["id"] for c in eligible],
            "gin_hit_count": sum(1 for c in candidates if "distinctive_lexical" in c.get("branches", [])),
            "relaxed_lexical_fallback_used": any(bool(c.get("relaxed_fallback_used")) for c in candidates),
            "lexical_only_candidate_count": sum(1 for c in candidates if c.get("branches") == ["distinctive_lexical"]),
            "lexical_only_eligible_count": sum(1 for c in eligible if c.get("branches") == ["distinctive_lexical"]),
            "bm25_enabled": any(c.get("bm25_raw") is not None for c in candidates),
            "eligibility_rejections": eligibility_rejections,
            "vector_strategy": vector_strategies[0] if len(vector_strategies) == 1 else vector_strategies,
            "database_cache": getattr(app.state, "live_search_cache", {"state": "not_checked"}),
        },
        "entity_diagnostics": entity_diagnostics,
        "l2_diagnostics": l2_diagnostics,
        "recommendations": recs,
        **({"fallback": fallback} if fallback else {}),
    }


def _compute_db_backed_recommendations(body: RecommendRequest, identity=None) -> dict:
    """
    Bounded live recommendation engine directly inside PostgreSQL.
    Bypasses in-memory DataFrame/BM25 load entirely:
    1. Uses HNSW for vector search
    2. Uses GIN for lexical search
    3. Merges top candidates in PostgreSQL
    4. Reranks only the bounded candidate set when requested
    """
    t_start = time.perf_counter()
    with SessionLocal() as db:
        identity = identity or _get_dataset_identity(body.dataset)
        schema = (identity or {}).get("schema_name") or resolve_schema(db, body.dataset)
        set_search_path(db, schema)
        range_start, range_end = _date_range(
            body.date_from,
            body.date_to,
            LIVE_PUBLICATION_ZONE if identity and identity.get("pipeline_type") == "live" else timezone.utc,
        )

        source_art = None
        source_dict = None
        embedding = None
        query_text = body.query
        retrieval_query_text = query_text
        raw_method = (body.method or "hybrid+rerank").lower().strip()
        effective_method = {"tfidf": "bm25", "dense": "semantic"}.get(raw_method, raw_method)
        live_dataset = (identity or {}).get("pipeline_type") == "live"
        if live_dataset and body.query and effective_method == "hybrid+rerank" and (config.LIVE_MODEL_URL or config.LIVE_CPU):
            # The Live notebook supplies embeddings and entities, without a cross-encoder.
            effective_method = "hybrid"

        if body.article_id:
            source_art = ArticleRepository.get_article(db, str(body.article_id))
            if source_art:
                return _compute_live_article_recommendations(db, body, source_art, t_start)
            raise HTTPException(status_code=404, detail="Article not found in the selected live dataset.")
        elif body.query:
            if effective_method != "bm25":
                if live_dataset:
                    require_live_models()
                else:
                    require_models()
                try:
                    from src.model_registry import get_embedder
                    embedder = get_embedder(role="live" if live_dataset else "precompute")
                    embedding = embedder.encode([body.query])[0]
                except Exception as e:
                    if live_dataset and config.LIVE_MODEL_URL:
                        raise HTTPException(503, "Live Kaggle embedding failed. Check the worker connection and retry.") from e
                    print(f"[IndustrialLive] Embedding query fallback: {e}")
                    embedding = None
            if effective_method == "semantic":
                retrieval_query_text = None

        if not source_dict and not query_text:
            raise HTTPException(status_code=400, detail="Invalid request parameters.")

        t_retrieval_start = time.perf_counter()
        search_limit = min(max(body.top_k * 3, 20), config.N_CANDIDATES)
        candidates = ArticleRepository.retrieve_hybrid_candidates(
            db,
            embedding=embedding,
            query_text=retrieval_query_text,
            limit=search_limit,
            n_retrieve=max(search_limit, 50),
            section=body.section,
            subsection=body.subsection,
            date_from=range_start,
            date_to=range_end,
            exclude_id=str(body.article_id) if body.article_id else None,
        )
        t_retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000
        vector_strategies = sorted({
            str(c.get("vector_strategy")) for c in candidates
            if c.get("vector_strategy") and c.get("vector_strategy") != "none"
        })
        vector_strategy = (
            vector_strategies[0] if len(vector_strategies) == 1
            else (vector_strategies if vector_strategies else "not_used")
        )
        vector_pool_probe = next(
            (c.get("vector_pool_probe") for c in candidates if c.get("vector_pool_probe") is not None),
            None,
        )

        if not candidates:
            empty_payload = {
                "method": body.method,
                "effective_method": effective_method,
                "engine": "PostgreSQL Industrial Engine (HNSW + GIN FTS)",
                "source": "live",
                "dataset": body.dataset or "default",
                "source_article": source_dict,
                "low_confidence": True,
                "best_relevance": 0.0,
                "timings": {"total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
                "recommendations": [],
                "notes": ["No matching candidates found in PostgreSQL."],
            }
            return _sort_search_payload(empty_payload, body.result_sort) if body.query else empty_payload

        if effective_method == "hybrid+rerank" and body.query:
            ce_cap = min(max(body.top_k + 6, 12), 18)
            candidates = candidates[:ce_cap]

        t_rerank_ms = 0.0
        rerank_scores = []
        is_gpu = False
        if effective_method == "hybrid+rerank":
            t_rerank_start = time.perf_counter()
            try:
                from src.reranker import Reranker
                reranker = Reranker()
                passages = [c["text_rerank"] for c in candidates]
                rerank_q = source_art.text_rerank if source_art and source_art.text_rerank else query_text
                rerank_scores = reranker.score_pairs(rerank_q, passages, is_search=bool(body.query))
                is_gpu = getattr(reranker, "last_used_remote", False)
            except Exception as e:
                print(f"[IndustrialLive] Reranker exception: {e}")
                rerank_scores = []
            t_rerank_ms = (time.perf_counter() - t_rerank_start) * 1000

        # Reuse vectors & metadata projected during retrieval; fall back to ORM only if absent.
        need_hydrate = any("embedding" not in c for c in candidates)
        row_by_id = {}
        if need_hydrate:
            cand_ids = [c["id"] for c in candidates]
            cand_rows = db.query(Article).filter(Article.id.in_(cand_ids)).all()
            row_by_id = {str(a.id): a for a in cand_rows}
        max_views, max_date = _get_schema_bounds(db, schema)
        if source_art:
            source_row = source_art.to_dict()
            # ORM serializer formats dates for the API; scoring requires datetime arithmetic.
            source_row["date"] = source_art.date
        else:
            from src.story_signals import extract_story_signals
            q_sig = extract_story_signals(query_text or "", "", "")
            source_row = {
                "title": query_text or "",
                "description": "",
                "body": "",
                "story_terms_list": q_sig["terms"],
                "story_identifiers": q_sig["identifiers"],
                "story_election_years": q_sig["election_years"],
            }
        dense_vals = np.asarray([float(c.get("dense_score", 0.0)) for c in candidates])
        bm25_vals = np.asarray([float(c.get("bm25_score", 0.0)) for c in candidates])
        dense_order = list(np.argsort(-dense_vals))
        bm25_order = [int(i) for i in np.argsort(-bm25_vals) if bm25_vals[i] > 0]
        dense_rank = {i: r + 1 for r, i in enumerate(dense_order)}
        bm25_rank = {i: r + 1 for r, i in enumerate(bm25_order)}
        dense_norm = rank_adjusted_dense_norm(dense_vals, [dense_rank[i] for i in range(len(candidates))])
        bm25_norm = self_normalized_bm25(bm25_vals)
        has_ce = effective_method == "hybrid+rerank" and len(rerank_scores) == len(candidates)
        if has_ce:
            rerank_arr = np.asarray(rerank_scores, dtype=float)
            relevance = (config.WEIGHT_RERANK * rerank_arr + config.WEIGHT_BM25 * bm25_norm
                         + config.WEIGHT_DENSE * dense_norm)
            ce_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-rerank_arr))}
        else:
            rerank_arr = None
            if effective_method == "bm25":
                relevance = bm25_norm
            elif effective_method == "semantic":
                relevance = dense_norm
            else:
                relevance = config.LIVE_WEIGHT_DENSE * dense_norm + config.LIVE_WEIGHT_BM25 * bm25_norm
            ce_rank = {}
        parts, final_scores = {}, np.asarray(relevance, dtype=float).copy()
        if body.use_boosts:
            for i, c in enumerate(candidates):
                raw_ce = float(rerank_arr[i]) if has_ce else None
                parts[i] = boost_parts(source_row if source_art else None, c, max_views, max_date,
                                       bm25_rank.get(i), dense_rank.get(i), raw_ce)
                final_scores[i] = relevance[i] * parts[i]["domain_multiplier"] + parts[i]["agreement_adjustment"]
        raw_order = list(np.argsort(-final_scores))
        raw_rank = {int(i): r + 1 for r, i in enumerate(raw_order)}
        vectors = np.asarray([
            c["embedding"] if c.get("embedding") is not None else (
                row_by_id[c["id"]].embedding if row_by_id.get(c["id"]) and row_by_id[c["id"]].embedding is not None
                else [0.0] * config.EMBEDDING_DIM
            )
            for c in candidates
        ], dtype=np.float32)
        order = (mmr(final_scores, vectors @ vectors.T, body.top_k,
                     config.MMR_LAMBDA_SEARCH if body.query else config.MMR_LAMBDA,
                     config.MMR_THETA_SEARCH if body.query else config.MMR_THETA)
                 if body.diversify else raw_order[:body.top_k])
        calibrator, recs = ConfidenceCalibrator(), []
        for out_rank, i in enumerate(order, start=1):
            i = int(i)
            c, art = candidates[i], row_by_id.get(candidates[i]["id"])
            article_payload = {
                k: v for k, v in c.items()
                if k not in ("embedding", "story_identifiers", "story_terms_list", "story_election_years")
            }
            cand_row = art.to_dict() if art else c
            raw_ce = float(rerank_arr[i]) if has_ce else None
            agree, _ = evaluate_signal_agreement(bm25_rank.get(i), dense_rank.get(i), raw_ce, ce_rank.get(i))
            next_rel = float(relevance[order[out_rank]]) if out_rank < len(order) else None
            conf = calibrator.calibrate(float(relevance[i]), next_rel, agree, 3 if has_ce else 2)
            reason = build_evidence_reason(
                source_row, cand_row, bm25_rank=bm25_rank.get(i), dense_rank=dense_rank.get(i),
                rerank_score=raw_ce, confidence_info=conf,
                scores={"blend": float(relevance[i]), "bm25_norm": float(bm25_norm[i]),
                        "dense_norm": float(dense_norm[i]), "boost_items": parts.get(i),
                        "boosted_raw": float(final_scores[i]), "platt_calibrated": conf["calibrated_prob"]},
                rank_raw=raw_rank[i], final_rank=out_rank, bm25_query=query_text,
                cosine=float(dense_vals[i]), rerank_rank=ce_rank.get(i))
            recs.append({"article": article_payload, "score": conf["calibrated_prob"],
                         "boosted_score": round(float(final_scores[i]), 4),
                         "rerank_score": round(raw_ce, 4) if raw_ce is not None else 0.0,
                         "rank": out_rank, "rank_raw": raw_rank[i],
                         "confidence_band": conf["band"], "margin": conf["margin"],
                         "agreement_count": agree, "reason": reason})

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        payload = {
            "method": body.method,
            "effective_method": effective_method,
            "engine": "PostgreSQL Industrial Engine (adaptive KNN/HNSW + GIN FTS)",
            "device": "Remote Cloud GPU" if is_gpu else "Local CPU",
            "is_gpu": is_gpu,
            "source": "live",
            "dataset": body.dataset or "default",
            "source_article": source_dict,
            "low_confidence": False,
            "best_relevance": recs[0]["score"] if recs else 0.0,
            "timings": {
                "total_ms": total_ms,
                "retrieval_ms": round(t_retrieval_ms, 2),
                "rerank_ms": round(t_rerank_ms, 2),
                "throughput_rps": round(1000.0 / max(total_ms, 0.1), 1),
                "source": "postgresql_industrial_live",
            },
            "notes": [f"⚡ Industrial Live Path ({total_ms}ms)"],
            "recommendations": recs,
            "retrieval_limits": {
                "candidate_limit": min(body.top_k * 3, config.N_CANDIDATES),
                "vector_strategy": vector_strategy,
                "approximate_vector_search": vector_strategy == "hnsw",
                "exact_knn_max_filtered_rows": config.LIVE_EXACT_KNN_MAX_ROWS,
                "filtered_pool_probe": vector_pool_probe,
                "filtered_pool_probe_capped": bool(
                    vector_pool_probe == config.LIVE_EXACT_KNN_MAX_ROWS + 1
                ),
                "filtered_hnsw_note": (
                    "Large filtered pools use bounded relaxed HNSW followed by an exact re-sort; recall remains approximate."
                    if vector_strategy == "hnsw" and any((body.section, body.subsection, body.date_from, body.date_to))
                    else None
                ),
            },
        }
        if source_art:
            payload = _attach_fallback(payload, source_art, [r["article"]["id"] for r in recs])
        return _sort_search_payload(payload, body.result_sort) if body.query else payload


@app.post("/api/recommend")
def recommend(body: RecommendRequest):
    if not body.query and not body.article_id:
        raise HTTPException(
            status_code=400,
            detail="Please provide either 'query' (for search) or 'article_id' (for similar articles).",
        )

    if body.fresh_live_run and (body.dataset or "default") == "default":
        raise HTTPException(status_code=400, detail="Select a live dataset for a fresh live run.")
    ds_info = _get_dataset_identity(body.dataset or "default")
    if not ds_info:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    # 1. Check Sub-1ms In-Memory TTL Cache
    live_article = ds_info.get("pipeline_type") == "live" and body.article_id and not body.query
    if "algorithm" in body.model_fields_set and not live_article:
        raise HTTPException(status_code=400, detail="Select the algorithm on a live article, or compare separate cached datasets.")
    if body.fresh_live_run and not live_article:
        raise HTTPException(status_code=400, detail="A fresh live run requires an article in a live dataset.")
    effective_method = "live_story_hybrid" if live_article else body.method
    pipeline_version = config.get_pipeline_version()
    _rec_cache.ensure_version(pipeline_version)
    _date_range(body.date_from, body.date_to, LIVE_PUBLICATION_ZONE if ds_info.get("pipeline_type") == "live" else timezone.utc)
    feature_token = _live_cache_feature_token(_live_feature_settings(body)) if live_article else ""
    cache_key = repr((pipeline_version, body.dataset, body.article_id, body.query, body.section, body.subsection,
                      body.date_from, body.date_to, body.result_sort, effective_method,
                      body.top_k, body.diversify, body.use_boosts, body.calibrate,
                      body.candidate_strategy, body.model_version, body.year, body.algorithm,
                      body.as_of.isoformat() if body.as_of else None,
                      body.retrieval_mode, feature_token))
    cache_started = time.perf_counter()
    cached_payload = None if body.fresh_live_run else _rec_cache.get(cache_key)
    if cached_payload:
        cached_copy = dict(cached_payload)
        prev_timings = cached_payload.get("timings") or {}
        cached_copy["notes"] = list(cached_copy.get("notes", [])) + ["⚡ Instant Cache Hit (< 1ms)"]
        cached_copy["timings"] = {
            "total_ms": round((time.perf_counter() - cache_started) * 1000, 3),
            "cache_hit": True, "source": "memory_cache", "query_embed_ms": 0.0,
            "dense_scan_ms": 0.0, "dense_ms": 0.0, "retrieval_ms": 0.0,
            "rerank_ms": 0.0, "blend_ms": 0.0, "boosts_ms": 0.0,
            "mmr_ms": 0.0, "calibration_ms": 0.0,
            "entity_ms": 0.0, "l2_ms": 0.0,
            "entity_status": prev_timings.get("entity_status"),
            "l2_status": prev_timings.get("l2_status"),
            "l2_mode": prev_timings.get("l2_mode"),
            "entity_adjustments": prev_timings.get("entity_adjustments"),
        }
        record_live_query(effective_method, 'search' if body.query else 'similar', cached_copy['timings'],
                          article_id=body.article_id, source='memory_cache')
        return cached_copy

    # Live datasets always use bounded PostgreSQL HNSW/GIN retrieval.
    if ds_info.get("pipeline_type") == "live":
        try:
            payload = _compute_db_backed_recommendations(body, ds_info)
        except Exception as exc:
            record_live_query(effective_method, 'search' if body.query else 'similar',
                              {'total_ms': (time.perf_counter()-cache_started)*1000,
                               'error_type': type(exc).__name__, 'algorithm': body.algorithm},
                              article_id=body.article_id, source='postgresql_live')
            raise
        record_live_query(effective_method, 'search' if body.query else 'similar', payload.get('timings', {}),
                          article_id=body.article_id, source='postgresql_live')
        _rec_cache.set(cache_key, payload)
        return payload

    # Precomputed recommendations represent similar-article requests with or without MMR diversity.
    use_precomputed = bool(
        body.article_id
        and not body.query
        and not body.section
        and body.method == "hybrid+rerank"
        and body.use_boosts
        and body.top_k <= config.TOP_K
    )
    if use_precomputed:
        t_pre_start = time.perf_counter()
        with SessionLocal() as db:
            set_search_path(db, ds_info["schema_name"])
            source_art = ArticleRepository.get_article(db, str(body.article_id))
            if source_art is None:
                raise HTTPException(status_code=404, detail="Article not found in the selected dataset.")
            source_dict = source_art.to_dict()
            # Published rows remain readable after model or scoring settings change.
            precomputed = ArticleRepository.get_precomputed_recommendations(
                db, str(body.article_id), limit=body.top_k, diversify=body.diversify,
                model_version=(body.model_version or "384d").lower(),
            )
        pre_ms = round((time.perf_counter() - t_pre_start) * 1000, 2)
        from src.evidence import enrich_recommendation_evidence
        enrich_recommendation_evidence(source_dict, precomputed)
        mode_str = "MMR Diversified" if body.diversify else "Pure Relevance (No MMR)"
        payload = {
            "method": "postgresql_precomputed_rerank",
            "engine": "PostgreSQL pgvector (384D BGE-Small)",
            "source": "postgresql",
            "dataset": body.dataset or "default",
            "model_version": "384d",
            "source_article": source_dict,
            "diversify": body.diversify,
            "low_confidence": not precomputed,
            "current_pipeline_version": pipeline_version,
            "requires_recompute": any(r.get("pipeline_version") != pipeline_version for r in precomputed),
            "best_relevance": precomputed[0].get("score", 0.0) if precomputed else 0.0,
            "timings": {
                "total_ms": pre_ms,
                "db_lookup_ms": pre_ms,
                "throughput_rps": round(1000.0 / max(pre_ms, 0.1), 1),
                "source": "postgresql_precomputed",
            },
            "notes": [f"⚡ Served directly from PostgreSQL ({pre_ms}ms, {mode_str})"],
            "recommendations": [{
                "article": {
                    **_article_dict(r),
                    "rank": r.get("rank", 1),
                    "rank_raw": r.get("rank_raw", 1),
                    "score": r.get("score", 0.0),
                    "rerank_score": r.get("rerank_score", 0.0),
                },
                "score": r.get("score", 0.0),
                "boosted_score": r.get("boosted_score"),
                "rank": r.get("rank", 1),
                "rank_raw": r.get("rank_raw", 1),
                "rerank_score": r.get("rerank_score", 0.0),
                "pipeline_version": r.get("pipeline_version"),
                "reason": r.get("reason") or f"Rank #{r.get('rank', 1)} precomputed",
                "evidence": r.get("evidence"),
            } for r in precomputed],

        }
        record_live_query(
            method="postgresql_precomputed_rerank",
            query_type="similar",
            timings=payload["timings"],
            article_id=str(body.article_id),
            source="postgresql",
        )
        final_payload = _attach_fallback(
            payload,
            source_art,
            [r.get("id") for r in precomputed],
        )
        _rec_cache.set(cache_key, final_payload)
        return final_payload

    # 2. Check if an in-memory Recommender exists for this dataset
    active_rec = get_recommender(body.dataset)

    # 3. If in-memory recommender is not loaded (or dataset is a Live pipeline dataset),
    # use the Industrial Database-Backed Hybrid Pipeline (HNSW + GIN FTS)
    if active_rec is None:
        payload = _compute_db_backed_recommendations(body, ds_info)
        _rec_cache.set(cache_key, payload)
        return payload

    try:
        result = active_rec.recommend(
            query=body.query,
            article_id=str(body.article_id) if body.article_id else None,
            top_k=body.top_k,
            method=body.method,
            use_boosts=body.use_boosts,
            diversify=body.diversify,
            calibrate=body.calibrate,
            section=body.section,
            subsection=body.subsection,
            date_from=body.date_from,
            date_to=body.date_to,
            candidate_strategy=body.candidate_strategy or "quota",
        )
        payload = _result_json(result, body.method, active_rec)
        if body.query:
            payload = _sort_search_payload(payload, body.result_sort)
        payload["dataset"] = body.dataset or "default"
        record_live_query(
            method=body.method,
            query_type="search" if body.query else "similar",
            timings=getattr(result, "timings", {}),
            query_str=body.query,
            article_id=str(body.article_id) if body.article_id else None,
            source="live",
        )
        # Only article-to-article requests have a section to scope "trending" to.
        if body.article_id:
            try:
                with SessionLocal() as db:
                    schema = resolve_schema(db, body.dataset)
                    set_search_path(db, schema)
                    source_art = ArticleRepository.get_article(db, str(body.article_id))
            except Exception as e:
                print(f"[Fallback] source lookup failed: {e}")
                source_art = None
            if source_art is not None:
                payload["source_article"] = source_art.to_dict()
                payload = _attach_fallback(
                    payload,
                    source_art,
                    [r.article.get("id") for r in result.recommendations],
                )
        _rec_cache.set(cache_key, payload)
        return payload
    except KeyError:
        raise HTTPException(status_code=404, detail="Article not found in the search index.")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sections")
def sections(pipeline: str = Query("384d"), dataset: str = Query("default")):
    """Return section facets from the selected dataset's isolated schema."""
    m_ver = pipeline.lower()
    identity = _get_dataset_identity(dataset)
    if not identity:
        if dataset == "default":
            return {"sections": [], "subsections": [], "section_subsections": {},
                    "pipeline": m_ver, "dataset": dataset}
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        with SessionLocal() as db:
            set_search_path(db, identity["schema_name"])
            facets = ArticleRepository.get_section_facets(db)
            return {**facets, "pipeline": m_ver, "dataset": dataset}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ─── Serve Frontend Static Files ────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/")
def serve_index():
    """Serve the frontend index.html."""
    return FileResponse(FRONTEND_DIR / "index.html")


def _icon_response():
    """Serve the SVG app icon, or a silent 204 if it is missing."""
    icon = FRONTEND_DIR / "favicon.svg"
    if icon.exists():
        return FileResponse(icon, media_type="image/svg+xml")
    return Response(status_code=204)


@app.get("/favicon.svg", include_in_schema=False)
def serve_favicon_svg():
    return _icon_response()


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    """
    Browsers request /favicon.ico automatically. Without a handler this logs a
    noisy 404 on every page load, so we answer it with the SVG icon (or a 204).
    """
    return _icon_response()


# Mount static dirs for CSS and JS
app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
app.mount("/js",  StaticFiles(directory=FRONTEND_DIR / "js"),  name="js")


@app.middleware("http")
async def _revalidate_static(request, call_next):
    """Force revalidation of CSS/JS so edits are not masked by a stale browser cache.

    Starlette's StaticFiles sends ETag/Last-Modified but no Cache-Control, so browsers
    reuse the asset without asking. `no-cache` still answers with a fast 304 when the
    file is unchanged.
    """
    response = await call_next(request)
    if request.url.path.startswith(("/css/", "/js/")):
        response.headers["Cache-Control"] = "no-cache"
    return response


# ─── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    import socket
    import sys

    port = int(os.environ.get("PORT", 5000))
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])

    # Pre-flight check: is port already occupied?
    def _is_port_in_use(port_num: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(("127.0.0.1", port_num)) == 0

    if _is_port_in_use(port):
        print("\n" + "=" * 70, flush=True)
        print(f" [PORT ALREADY IN USE] Port {port} is ALREADY running the backend server!", flush=True)
        print(f" You do not need to start it again. Open your browser:", flush=True)
        print(f"   👉 http://localhost:{port}", flush=True)
        print(f"", flush=True)
        print(" If you want to restart it fresh, stop the running instance first:", flush=True)
        print("   Get-Process python | Stop-Process -Force", flush=True)
        print(" Then run: python api/server.py", flush=True)
        print("=" * 70 + "\n", flush=True)
        sys.exit(0)

    print("\n" + "=" * 70, flush=True)
    print("  Indian Express AI News Recommendation Platform (NewsRec v2.0)", flush=True)
    print(f"  Backend server running on: http://localhost:{port}", flush=True)
    print(f"  Open in your web browser:  http://localhost:{port}", flush=True)
    print("  Press CTRL+C to stop the server.", flush=True)
    print("=" * 70 + "\n", flush=True)

    uvicorn.run("api.server:app", host="0.0.0.0", port=port, reload=False)
