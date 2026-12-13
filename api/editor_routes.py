"""
Editor and PostgreSQL API routes:
- Database health check & table setup
- CSV upload & background ingestion task triggering
- Ingestion progress polling
- Instant precomputed recommendations endpoint
"""
import os
import json
import uuid
import threading
from contextvars import copy_context
from pathlib import Path
from typing import Optional, List, Any, Union
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import text

import config
from api.model_routes import require_live_models, require_models
import time
from db.connection import active_engine, cached_engine, get_db, check_db_health, init_db, resolve_schema, set_search_path
from db.models import Article, IngestionJob
from db import job_cancel
from db.repository import ArticleRepository
from db.dataset_repository import DatasetRepository
from db.monitoring_repository import MonitoringRepository
from monitoring.resource_monitor import take_snapshot
from db.pipeline import (
    run_ingestion_pipeline,
    _load_full_corpus,
    _precompute_for_article,
    _reverse_push_cached,
)
from src.data_loader import clean_dataframe, clean_dataframe_live
from src.model_registry import get_embedder
from src.reranker import Reranker
from src.retrieval import BM25Index
from src.scoring import json_ids
from src.evidence import enrich_recommendation_evidence

router = APIRouter(prefix="/api/db", tags=["Database & Editor"])

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Cancel must actually stop the background worker, not just flip a DB flag.
# The worker polls this set between stages and between embedding batches.
_cancelled_jobs = set()
_cancel_lock = threading.Lock()


def _request_cancel(job_id: str) -> None:
    with _cancel_lock:
        _cancelled_jobs.add(job_id)


def _is_cancelled(job_id: str) -> bool:
    with _cancel_lock:
        return job_id in _cancelled_jobs


def _clear_cancel(job_id: str) -> None:
    with _cancel_lock:
        _cancelled_jobs.discard(job_id)


from src import compute_control


def _check_cancel(job_id: str) -> None:
    """Raise inside the worker the moment a user cancels the job."""
    if _is_cancelled(job_id):
        raise InterruptedError("Job cancelled by user.")
    compute_control.boundary(job_id, lambda: _is_cancelled(job_id))


class _LiveProgress:
    """Thread-safe progress state persisted to the job row by a heartbeat.

    Some operations (pandas CSV read, per-article token budgeting, model load)
    cannot report sub-progress themselves.  Without a heartbeat the job row goes
    quiet for minutes and the UI correctly reports "no new update" — which looks
    identical to a dead worker.  The heartbeat rewrites the message with a live
    elapsed counter every 2s so activity is always visible, while the worker
    updates the real counts between chunks/batches.
    """

    # Each stage owns a slice of the bar so it only ever moves forward.
    STAGE_WEIGHTS = {
        "PARSE": (0.00, 0.08),
        "CLEAN": (0.08, 0.45),
        "STORAGE": (0.45, 0.60),
        "EMBED": (0.60, 0.85),
        "ENTITY": (0.85, 1.00),
    }

    def __init__(self, job_id: str, dataset_id: str, t_start: float):
        self.job_id = job_id
        self.dataset_id = dataset_id
        self.t_start = t_start
        self._lock = threading.Lock()
        self.stage = "PARSE"
        self.detail = "Reading and validating uploaded CSV..."
        self.done = 0
        self.total = 0
        self.base_total = 0          # authoritative article count once known
        self.w0, self.w1 = self.STAGE_WEIGHTS["PARSE"]
        self._stop = threading.Event()
        self._thread = None

    def set(self, stage=None, detail=None, done=None, total=None, base_total=None):
        with self._lock:
            if stage is not None and stage != self.stage:
                self.stage = stage
                if stage in self.STAGE_WEIGHTS:
                    self.w0, self.w1 = self.STAGE_WEIGHTS[stage]
            if detail is not None:
                self.detail = detail
            if done is not None:
                self.done = int(done)
            if total is not None:
                self.total = int(total)
            if base_total is not None:
                self.base_total = max(1, int(base_total))

    def counts(self):
        """Weighted, monotonic (processed, total) pair for the progress bar."""
        with self._lock:
            if self.job_id.startswith("job_live_csv_"):
                return self.done, self.base_total
            frac = min(1.0, max(0.0, self.done / self.total)) if self.total else 0.0
            pct = self.w0 + (self.w1 - self.w0) * frac
            return round(pct * self.base_total), self.base_total

    def message(self):
        with self._lock:
            return f"STAGE:{self.stage}|{self.detail} · {int(time.time() - self.t_start)}s elapsed"

    def start(self):
        self.flush()
        self._thread = threading.Thread(
            target=copy_context().run, args=(self._beat,), daemon=True, name=f"progress-{self.job_id}"
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)

    def _beat(self):
        while not self._stop.wait(2.0):
            self.flush()

    def flush(self):
        from db.connection import SessionLocal, resolve_schema, set_search_path
        msg = self.message()
        done, total = self.counts()
        hb = None
        try:
            hb = SessionLocal()
            set_search_path(hb, resolve_schema(hb, self.dataset_id))
            ArticleRepository.update_job(
                hb, self.job_id,
                message=msg, processed_articles=done, total_articles=total or None,
            )
        except Exception as e:
            print(f"[LiveProgress] heartbeat failed: {e}")
        finally:
            if hb is not None:
                hb.close()


# The precomputed path runs a cross-encoder over every article, so uploads stay small.
# The live path only cleans + embeds, so it accepts ~100k-row CSVs (300-400 MB).
# Both are env-overridable without a code change.
MAX_FILE_SIZE = int(os.getenv("NEWSREC_MAX_UPLOAD_MB", "50")) * 1024 * 1024
MAX_LIVE_FILE_SIZE = int(os.getenv("NEWSREC_MAX_LIVE_UPLOAD_MB", "600")) * 1024 * 1024


def _require_idle(db: Session, dataset_id: str = "default") -> None:
    """Only one ingestion job at a time per dataset: two would fight for CPU and the model cache."""
    schema = resolve_schema(db, dataset_id)
    set_search_path(db, schema)
    active = ArticleRepository.get_active_job(db)
    if active:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        job_time = active.updated_at or active.created_at
        is_stale = False
        if job_time:
            if job_time.tzinfo is None:
                diff_sec = (datetime.now() - job_time).total_seconds()
            else:
                diff_sec = (now - job_time).total_seconds()
            if diff_sec > 600:  # 10 minutes without progress
                is_stale = True

        if is_stale and active.reverse_strategy != "cached" and not active.id.startswith("kg-"):
            active.status = "failed"
            active.error = "Auto-failed stale job: no progress recorded for > 10 minutes."
            active.message = "Job timed out or interrupted."
            db.commit()
        else:
            raise HTTPException(
                status_code=409,
                detail=f"Ingestion job '{active.id}' ({active.filename}) in dataset '{dataset_id}' is currently running. Please wait for it to finish.",
            )


def _launch(db: Session, job_id: str, filename: str, csv_source: Path, dataset_id: str = "default", **kwargs) -> None:
    """Record the job, then run the (long) ingestion pipeline off the request thread."""
    _precompute_strategy(db, dataset_id)
    schema = resolve_schema(db, dataset_id)
    set_search_path(db, schema)
    # Concurrent uploads can both pass the initial idle check while streaming.
    db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:schema))"), {"schema": schema})
    _require_idle(db, dataset_id)
    ArticleRepository.create_job(
        db, job_id=job_id, filename=filename, pipeline_type="cached",
        reverse_strategy="cached",
    )
    threading.Thread(
        target=copy_context().run,
        args=(run_ingestion_pipeline, csv_source, job_id),
        kwargs={**kwargs, "dataset_id": dataset_id},
        daemon=True,
    ).start()


def _precompute_strategy(db: Session, dataset_id: str) -> str:
    try:
        return DatasetRepository.precompute_strategy(db, dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


def _require_live_dataset(db: Session, dataset_id: str) -> None:
    identity = DatasetRepository.get_dataset_identity(db, dataset_id)
    if not identity or identity["pipeline_type"] != "live":
        raise HTTPException(status_code=422, detail="Select a live dataset for this operation.")


def _reload_live_engine(dataset_id: str = "default") -> None:
    """Re-sync the in-process engine after the corpus changed (late import: circular)."""
    if config.KAGGLE_CHILD:
        return
    from api.server import reload_engine_from_postgres
    reload_engine_from_postgres(dataset_id=dataset_id)


@router.get("/health")
def db_health(dataset: Optional[str] = Query("default")):
    """Returns PostgreSQL connection status, pgvector extension readiness, and article counts for the dataset."""
    health = check_db_health()
    if health["connected"]:
        try:
            from db.connection import SessionLocal
            with SessionLocal() as db:
                schema = resolve_schema(db, dataset)
                set_search_path(db, schema)
                health["dataset"] = dataset or "default"
                health["schema"] = schema
                health["total_articles"] = ArticleRepository.count_articles(db)
                health["embedded_articles"] = ArticleRepository.count_embedded_articles(db)
                health["total_recommendations"] = ArticleRepository.count_total_recommendations(db)
        except Exception as e:
            health["stats_error"] = str(e)
    return health


@router.post("/init")
def trigger_db_init():
    """Initializes pgvector extension and creates all database tables."""
    success = init_db()
    if not success:
        raise HTTPException(status_code=500, detail="Database initialization failed. Check logs.")
    return {"status": "success", "message": "PostgreSQL tables and extensions verified and ready."}


@router.post("/upload-csv", dependencies=[Depends(require_models)])
async def upload_csv(
    file: UploadFile = File(...),
    dataset: Optional[str] = Query("default"),
    db: Session = Depends(get_db)
):
    """
    Accepts CSV upload with security validation (path sanitization & size limit),
    launches background pipeline (Cleaning -> Postgres -> Embeddings -> pgvector Top 50 -> Reranker Top 10)
    targeted at the selected isolated dataset.
    """
    target_ds = dataset or "default"
    _precompute_strategy(db, target_ds)
    _require_idle(db, dataset_id=target_ds)  # before writing 50 MB, not after

    safe_filename = Path(file.filename or "articles.csv").name
    if not safe_filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    prefix = "sb_job" if cached_engine is not None and active_engine() is cached_engine else "job"
    job_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
    saved_path = UPLOAD_DIR / f"{job_id}_{safe_filename}"

    # Safe chunked write with max size enforcement
    size = 0
    with open(saved_path, "wb") as buffer:
        while chunk := await file.read(1024 * 1024):  # 1MB chunks
            size += len(chunk)
            if size > MAX_FILE_SIZE:
                buffer.close()
                saved_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"File too large. Maximum allowed size is {MAX_FILE_SIZE // (1024 * 1024)}MB.")
            buffer.write(chunk)

    _launch(db, job_id, safe_filename, saved_path, dataset_id=target_ds)

    return {
        "job_id": job_id,
        "filename": safe_filename,
        "dataset": target_ds,
        "reverse_strategy": "cached",
        "status": "processing",
        "message": f"File validated and uploaded to dataset '{target_ds}'. Ingestion pipeline running in background."
    }


class LivePreprocessPayload(BaseModel):
    dataset: Optional[str] = Field("default", description="Target dataset")
    batch_size: Optional[int] = Field(64, ge=16, le=256, description="Embedding batch size")
    recompute_all: Optional[bool] = Field(False, description="Re-encode all articles even if they already have embeddings")


@compute_control.managed("live")
def _run_live_preprocessing_worker(dataset_id: str, job_id: str, batch_size: int = 64, recompute_all: bool = False):
    """Background worker for live preprocessing: embeds articles without Cross-Encoder precomputation."""
    from db.connection import SessionLocal
    db = SessionLocal()
    t_start = time.time()
    resource_monitor = None
    exec_record_id = None
    schema = resolve_schema(db, dataset_id)
    set_search_path(db, schema)

    try:
        try:
            from monitoring.resource_monitor import BackgroundResourceMonitor
            resource_monitor = BackgroundResourceMonitor(interval_s=0.5)
            resource_monitor.start()
            exec_rec = MonitoringRepository.create_record(
                db,
                job_type="live_preprocessing",
                pipeline_version=config.get_pipeline_version(),
                job_id=job_id,
                dataset_id=dataset_id,
                metadata={"batch_size": batch_size, "recompute_all": recompute_all, "schema": schema},
            )
            exec_record_id = exec_rec.id
        except Exception as mon_err:
            print(f"[Live Preprocessing Monitoring] {mon_err}")

        from db.entities import bulk_replace_entities_batch
        from src.entities import extraction_text, get_entity_extractor

        ArticleRepository.update_job(db, job_id, status="processing", message="STAGE:SCAN|Checking embeddings and entity coverage...")
        extract_entities = config.LIVE_ENTITY_EXTRACTION_ENABLED
        version = config.ENTITY_EXTRACTION_VERSION
        needs_embedding = Article.embedding.is_(None)
        needs_entities = (Article.entity_signal_version.is_distinct_from(version)
                          | Article.entity_extraction_status.is_(None)
                          | Article.entity_extraction_status.notin_(("ok", "no_entities")))
        candidates = db.query(Article.id, needs_embedding.label("embed"), needs_entities.label("entities"))
        if not recompute_all:
            missing_features = needs_embedding | needs_entities if extract_entities else needs_embedding
            candidates = candidates.filter(missing_features)
        work = candidates.order_by(Article.id).all()
        total = len(work)
        ArticleRepository.update_job(db, job_id, total_articles=total, processed_articles=0,
                                     message=f"STAGE:SCAN|Found {total} articles to process.")
        for i in range(0, total, batch_size):
            _check_cancel(job_id)
            batch = work[i:i + batch_size]
            rows = db.query(Article.id, Article.title, Article.description, Article.body, Article.text_embed).filter(
                Article.id.in_([item.id for item in batch])
            ).all()
            by_id = {row.id: row for row in rows}
            embed_ids = [item.id for item in batch if item.id in by_id and (recompute_all or item.embed)]
            entity_ids = [item.id for item in batch if item.id in by_id and (recompute_all or item.entities)]
            if embed_ids:
                ArticleRepository.update_job(db, job_id, message=f"STAGE:EMBED|Generating {len(embed_ids)} embeddings...")
                texts = [by_id[aid].text_embed or
                         f"{by_id[aid].title}. {by_id[aid].description or ''} {by_id[aid].body or ''}"[:config.EMBED_TOKEN_BUDGET * 4]
                         for aid in embed_ids]
                vectors = get_embedder(role="live").encode(texts, batch_size=len(texts), normalize_embeddings=True)
                ArticleRepository.bulk_set_embeddings(db, embed_ids, vectors)
            if extract_entities and entity_ids:
                ArticleRepository.update_job(db, job_id, message=f"STAGE:ENTITY|Extracting GLiNER entities for {len(entity_ids)} articles...")
                texts = [extraction_text(by_id[aid].title, by_id[aid].description, by_id[aid].body) for aid in entity_ids]
                try:
                    entities = get_entity_extractor(role="live").extract(
                        texts, ids=entity_ids, batch_size=batch_size, cancel_check=lambda: _check_cancel(job_id))
                except InterruptedError:
                    raise
                except Exception as exc:
                    bulk_replace_entities_batch(db, {aid: [] for aid in entity_ids}, extraction_version=version,
                                                status_overrides={aid: ("failed", type(exc).__name__) for aid in entity_ids})
                    db.commit()
                    raise
                bulk_replace_entities_batch(db, dict(zip(entity_ids, entities)), extraction_version=version)
            compute_control.batch(job_id)
            processed = i + len(batch)
            ArticleRepository.update_job(db, job_id, processed_articles=processed,
                                         message=f"STAGE:STORAGE|Saved results for {processed} / {total} articles.")

        elapsed = round(time.time() - t_start, 2)
        if exec_record_id:
            from db.pipeline import _finish_monitoring
            _finish_monitoring(
                db, exec_record_id, resource_monitor, "completed",
                t_start, total, 0, {"embed_total_ms": elapsed * 1000}
            )

        ArticleRepository.update_job(
            db,
            job_id,
            status="completed",
            processed_articles=total,
            message=(f"STAGE:COMPLETE|Successfully preprocessed {total} articles in {elapsed}s." if total else
                     "STAGE:COMPLETE|All enabled live features are already up to date."),
        )

        # Reload engine for live search
        if total:
            _reload_live_engine(dataset_id=dataset_id)

    except Exception as e:
        db.rollback()
        print(f"[Live Preprocessing Error] {e}")
        ArticleRepository.update_job(
            db,
            job_id,
            status="cancelled" if isinstance(e, InterruptedError) else "failed",
            message=str(e) if isinstance(e, InterruptedError) else f"Live preprocessing failed: {e}",
            error=str(e),
        )
        if exec_record_id:
            try:
                from db.pipeline import _finish_monitoring
                _finish_monitoring(
                    db, exec_record_id, resource_monitor, "failed",
                    t_start, 0, 0, {}, error_message=str(e)
                )
            except Exception:
                pass
    finally:
        db.close()


@router.post("/preprocess-live", dependencies=[Depends(require_live_models)])
def preprocess_live(payload: LivePreprocessPayload, db: Session = Depends(get_db)):
    """
    Pipeline B: Fast Live Preprocessing
    Generates BGE-Small dense embeddings and lexical indexes for articles in the targeted dataset
    WITHOUT running expensive Cross-Encoder reranking or generating full-archive recommendation tables.
    """
    target_ds = (payload.dataset or "default").strip()
    _require_live_dataset(db, target_ds)
    _require_idle(db, dataset_id=target_ds)
    job_id = f"job_live_{uuid.uuid4().hex[:6]}"
    schema = resolve_schema(db, target_ds)
    set_search_path(db, schema)
    ArticleRepository.create_job(db, job_id=job_id, filename=f"live_preprocess_{target_ds}", pipeline_type="live")
    threading.Thread(
        target=copy_context().run,
        args=(_run_live_preprocessing_worker, target_ds, job_id, payload.batch_size, payload.recompute_all),
        daemon=True,
    ).start()
    return {
        "job_id": job_id,
        "dataset": target_ds,
        "status": "processing",
        "pipeline_type": "live",
        "message": f"Started live embedding generation for dataset '{target_ds}'."
    }


def _live_reusable_signals(db, rows):
    """Invalidate stale signals in the upsert transaction, even if inference is interrupted."""
    from src.entities import extraction_text

    incoming = {r["id"]: r for r in rows}
    keep_embeddings, keep_entities = set(), set()
    stale_embeddings, stale_entities = [], []
    previous = db.execute(text("""
        SELECT id, text_embed, embedding IS NOT NULL AS has_emb, title, description,
               left(ltrim(body), :chars) AS lead, entity_signal_version, entity_extraction_status
        FROM articles WHERE id = ANY(:ids) ORDER BY id FOR UPDATE
    """), {"ids": list(incoming), "chars": config.ENTITY_TEXT_MAX_CHARS}).mappings()
    for old in previous:
        aid = old["id"]
        row = incoming[aid]
        if old["has_emb"]:
            if old["text_embed"] == row["text_embed"]:
                keep_embeddings.add(aid)
            else:
                stale_embeddings.append(aid)
        if extraction_text(old["title"], old["description"], old["lead"]) != extraction_text(
                row["title"], row["description"], row["body"]):
            stale_entities.append(aid)
        elif (old["entity_signal_version"] == config.ENTITY_EXTRACTION_VERSION
              and old["entity_extraction_status"] in {"ok", "no_entities"}):
            keep_entities.add(aid)
    if stale_embeddings:
        db.execute(text("UPDATE articles SET embedding = NULL WHERE id = ANY(:ids)"),
                   {"ids": stale_embeddings})
    if stale_entities:
        db.execute(text("DELETE FROM article_entities WHERE article_id = ANY(:ids)"),
                   {"ids": stale_entities})
        db.execute(text("""
            UPDATE articles SET entity_signal_version = NULL, entity_extraction_status = 'pending',
                entity_count = 0, entity_error = NULL, entity_extracted_at = NULL
            WHERE id = ANY(:ids)
        """), {"ids": stale_entities})
    return keep_embeddings, keep_entities


@compute_control.managed("live")
def _run_live_csv_worker(dataset_id: str, job_id: str, csv_source: Path, batch_size: int = 64):
    """Background worker for live CSV ingestion: cleans, stores and embeds (never reranks)."""
    from db.connection import SessionLocal
    db = SessionLocal()
    t_start = time.time()
    resource_monitor = None
    exec_record_id = None
    total_clean = 0
    schema = resolve_schema(db, dataset_id)
    set_search_path(db, schema)

    # The heartbeat owns message/count columns so the UI always sees real
    # activity, even while pandas or the tokenizer is busy for minutes.
    progress = _LiveProgress(job_id, dataset_id, t_start)

    try:
        progress.start()
        ArticleRepository.update_job(db, job_id, status="processing")

        try:
            from monitoring.resource_monitor import BackgroundResourceMonitor
            resource_monitor = BackgroundResourceMonitor(interval_s=0.5)
            resource_monitor.start()
            exec_rec = MonitoringRepository.create_record(
                db,
                job_type="live_csv_ingestion",
                pipeline_version=config.get_pipeline_version(),
                job_id=job_id,
                dataset_id=dataset_id,
                metadata={"csv_file": csv_source.name, "batch_size": batch_size, "schema": schema},
            )
            exec_record_id = exec_rec.id
        except Exception as mon_err:
            print(f"[Live CSV Monitoring] {mon_err}")

        # 1. STREAMED PARSE -> CLEAN -> UPSERT -> EMBED/EXTRACT in bounded 5,000-row chunks.
        #    Avoids holding the full raw CSV + cleaned DataFrame in RAM, eliminates
        #    duplicate story-signal extraction, skips unchanged articles, and uses
        #    /process on dual-GPU workers so BGE (cuda:0) and GLiNER (cuda:1) overlap.
        import concurrent.futures
        est_rows = 0
        try:
            with open(csv_source, "rb") as fh:
                est_rows = max(1, sum(1 for _ in fh) - 1)
        except Exception:
            pass
        if est_rows:
            progress.set(base_total=est_rows)

        total_clean = 0
        processed_emb = 0
        ent_done = 0
        ent_failed = 0
        ent_entities = 0
        reused_emb = 0
        reused_ent = 0
        http_batch = max(16, int(batch_size or getattr(config, "LIVE_HTTP_BATCH_SIZE", 64)))
        if config.LIVE_CPU:
            http_batch = min(http_batch, 8)
        embed_micro = 128
        entity_micro = max(1, int(getattr(config, "ENTITY_MICROBATCH_SIZE", 32)))

        embedder = get_embedder(role="live")
        extractor = None
        if config.LIVE_ENTITY_EXTRACTION_ENABLED:
            from db.entities import bulk_replace_entities_batch
            from src.entities import (
                EntityExtractionCancelled,
                RemoteEntityWorkerError,
                extraction_text,
                get_entity_extractor,
            )
            extractor = get_entity_extractor(role="live")

        def _cancel_guard():
            _check_cancel(job_id)

        for chunk_df in pd.read_csv(csv_source, low_memory=False, chunksize=5000):
            _check_cancel(job_id)
            progress.set(stage="CLEAN", detail=f"Cleaning chunk ({total_clean:,} done)...")
            clean_df = clean_dataframe_live(chunk_df)
            del chunk_df
            if clean_df.empty:
                continue
            chunk_n = len(clean_df)
            total_clean += chunk_n

            # Convert once via to_dict('records') and preserve story_signals so
            # bulk_upsert_articles_fast does not recompute extract_story_signals().
            records = clean_df.to_dict("records")
            del clean_df
            rows_to_insert = []
            for r in records:
                dt = r.get("date")
                rows_to_insert.append({
                    "id": str(r["id"]),
                    "title": str(r["title"]),
                    "description": str(r["description"]),
                    "body": str(r["body"]),
                    "section": str(r["section"]),
                    "subsection": str(r["subsection"]),
                    "date": dt.to_pydatetime() if pd.notna(dt) else None,
                    "url": str(r["url"]),
                    "image": str(r["image"]),
                    "is_live": bool(r["is_live"]),
                    "premium": bool(r.get("premium", False)),
                    "page_views": int(r["page_views"]),
                    "unique_users": int(r["unique_users"]),
                    "linked_ids": json_ids(r["linked_ids"]),
                    "text_embed": str(r["text_embed"]),
                    "text_bm25": str(r["text_bm25"]),
                    "text_rerank": str(r["text_rerank"]),
                    "embed_token_count": int(r.get("embed_token_count", 0)),
                    "rerank_token_count": int(r.get("rerank_token_count", 0)),
                    "is_truncated": bool(r.get("is_truncated", False)),
                    "recipe_version": str(r.get("recipe_version", config.TEXT_RECIPE_VERSION)),
                    "story_identifiers": list(r.get("story_identifiers") or []),
                    "story_terms": list(r.get("story_terms") or []),
                    "story_terms_text": str(r.get("story_terms_text") or ""),
                    "story_events": list(r.get("story_events") or []),
                    "story_election_years": list(r.get("story_election_years") or []),
                    "story_signal_version": str(r.get("story_signal_version") or ""),
                })

            keep_embeddings, keep_entities = set(), set()
            progress.set(stage="STORAGE", detail=f"Storing {chunk_n:,} cleaned articles...")
            for chunk_start in range(0, len(rows_to_insert), 500):
                _check_cancel(job_id)
                batch = rows_to_insert[chunk_start:chunk_start + 500]
                embeddings, entities = _live_reusable_signals(db, batch)
                ArticleRepository.bulk_upsert_articles_fast(db, batch)
                keep_embeddings.update(embeddings)
                keep_entities.update(entities)

            both_rows = []
            emb_only_rows = []
            ent_only_rows = []
            for r in rows_to_insert:
                need_emb = r["id"] not in keep_embeddings
                need_ent = config.LIVE_ENTITY_EXTRACTION_ENABLED and r["id"] not in keep_entities
                if not need_emb:
                    reused_emb += 1
                if config.LIVE_ENTITY_EXTRACTION_ENABLED and not need_ent:
                    reused_ent += 1
                if need_emb and need_ent:
                    both_rows.append(r)
                elif need_emb:
                    emb_only_rows.append(r)
                elif need_ent:
                    ent_only_rows.append(r)

            progress.set(done=processed_emb + reused_emb)

            # A. Combined /process batches when both BGE and GLiNER are needed and
            #    the remote Live worker URL is configured (overlaps HTTP + DB write).
            if both_rows:
                if extractor is not None and extractor.base_url and not extractor._remote_broken:
                    progress.set(stage="EMBED_ENTITY", detail=f"Generating embeddings and extracting GLiNER entities ({processed_emb:,} embedded, {ent_done:,} articles checked for entities)...")
                    progress.flush()
                    batches = [both_rows[i:i + http_batch] for i in range(0, len(both_rows), http_batch)]

                    def _call_process(batch_items):
                        b_ids = [x["id"] for x in batch_items]
                        # BGE must receive the exact token-budgeted text_embed;
                        # GLiNER gets its separately prepared extraction text.
                        # Both lists are ordered like b_ids.
                        embed_texts = [x["text_embed"] for x in batch_items]
                        ent_texts = [extraction_text(x["title"], x["description"], x["body"])
                                     for x in batch_items]
                        return batch_items, b_ids, extractor.process_batch(
                            embedding_texts=embed_texts,
                            entity_texts=ent_texts,
                            embed=True,
                            entities=True,
                            embed_batch_size=embed_micro,
                            entity_batch_size=entity_micro,
                            ids=b_ids,
                            cancel_check=_cancel_guard,
                        )

                    try:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as io_pool:
                            future = io_pool.submit(_call_process, batches[0])
                            for next_idx in range(1, len(batches) + 1):
                                _check_cancel(job_id)
                                batch_items, b_ids, res = future.result()
                                if next_idx < len(batches):
                                    future = io_pool.submit(_call_process, batches[next_idx])
                                ArticleRepository.bulk_set_embeddings(db, b_ids, res["vectors"])
                                ent_map = dict(zip(b_ids, res["entities"]))
                                written, _ = bulk_replace_entities_batch(db, ent_map)
                                db.commit()
                                compute_control.batch(job_id)
                                processed_emb += len(b_ids)
                                ent_done += len(b_ids)
                                ent_entities += written
                                progress.set(
                                    done=processed_emb + reused_emb,
                                    detail=f"Embedded {processed_emb} / {total_clean} · entities {ent_done} ({ent_entities})",
                                )
                    except (EntityExtractionCancelled, InterruptedError):
                        raise
                    except RemoteEntityWorkerError:
                        if not extractor.cpu_fallback:
                            raise
                        # Only the tail after the last committed batch needs separate inference.
                        for pending_batch in batches[next_idx - 1:]:
                            emb_only_rows.extend(pending_batch)
                            ent_only_rows.extend(pending_batch)
                else:
                    emb_only_rows.extend(both_rows)
                    if extractor is not None:
                        ent_only_rows.extend(both_rows)

            # B. Embedding-only stage
            if emb_only_rows:
                progress.set(stage="EMBED", detail=f"Generating embeddings — {processed_emb} / {total_clean} articles")
                for i in range(0, len(emb_only_rows), http_batch):
                    _check_cancel(job_id)
                    sub = emb_only_rows[i:i + http_batch]
                    texts = [x["text_embed"] for x in sub]
                    ids = [x["id"] for x in sub]
                    vecs = embedder.encode(texts, batch_size=len(texts), normalize_embeddings=True)
                    ArticleRepository.bulk_set_embeddings(db, ids, vecs)
                    compute_control.batch(job_id)
                    processed_emb += len(sub)
                    progress.set(
                        done=processed_emb + reused_emb,
                        detail=f"Embedded {processed_emb} / {total_clean} articles ({round(processed_emb / max(total_clean, 1) * 100, 1)}%)",
                    )

            # C. Entity-only stage
            if ent_only_rows and extractor is not None:
                progress.set(stage="ENTITY", detail=f"Extracting GLiNER entities — {ent_done} / {total_clean} articles")
                progress.flush()
                for i in range(0, len(ent_only_rows), http_batch):
                    _check_cancel(job_id)
                    sub = ent_only_rows[i:i + http_batch]
                    ids = [x["id"] for x in sub]
                    texts = [extraction_text(x["title"], x["description"], x["body"]) for x in sub]
                    try:
                        batch_entities = extractor.extract(
                            texts, batch_size=http_batch, microbatch_size=entity_micro,
                            ids=ids, cancel_check=_cancel_guard,
                        )
                    except (EntityExtractionCancelled, InterruptedError):
                        raise
                    except RemoteEntityWorkerError:
                        raise
                    except Exception as exc:
                        ov = {aid: ("failed", type(exc).__name__) for aid in ids}
                        _, fc = bulk_replace_entities_batch(db, {aid: [] for aid in ids}, status_overrides=ov)
                        db.commit()
                        ent_failed += fc
                    else:
                        written, _ = bulk_replace_entities_batch(db, dict(zip(ids, batch_entities)))
                        db.commit()
                        ent_entities += written
                    ent_done += len(ids)
                    progress.set(
                        done=processed_emb + reused_emb,
                        detail=f"Extracted entities {ent_done} / {total_clean} articles ({ent_entities} entities)",
                    )

        if ent_failed:
            raise RuntimeError(f"GLiNER extraction failed for {ent_failed} articles. Run Live Preprocessing to retry.")
        if ent_done:
            entity_note = f". GLiNER extracted {ent_entities} entities across {ent_done} articles"
        elif reused_ent and config.LIVE_ENTITY_EXTRACTION_ENABLED:
            entity_note = f". GLiNER reused existing results for {reused_ent} articles"
        else:
            entity_note = ". GLiNER skipped"

        # Stop the heartbeat before writing the terminal row so it cannot be
        # overwritten by a late beat.
        progress.stop()
        elapsed = round(time.time() - t_start, 2)
        throughput = round(total_clean / max(elapsed, 0.001), 1)

        if exec_record_id:
            from db.pipeline import _finish_monitoring
            ext_stats = dict(extractor.stats) if extractor is not None else {}
            _finish_monitoring(
                db, exec_record_id, resource_monitor, "completed",
                t_start, total_clean, ent_failed, {
                    "embed_total_ms": elapsed * 1000,
                    "throughput_art_per_sec": throughput,
                    "reused_embeddings": reused_emb,
                    "reused_entities": reused_ent,
                    "http_batch_size": http_batch,
                    "entity_microbatch_size": entity_micro,
                    "worker_calls": ext_stats.get("calls", 0),
                    "process_calls": ext_stats.get("process_calls", 0),
                    "worker_retries": ext_stats.get("retries", 0),
                    "worker_failed_batches": ext_stats.get("failed_batches", 0),
                },
            )

        ArticleRepository.update_job(
            db, job_id, status="completed", processed_articles=total_clean, total_articles=total_clean,
            message=f"STAGE:COMPLETE|Successfully ingested and embedded {total_clean} articles in {elapsed}s ({throughput} art/s){entity_note}. Ready for live search."
        )

        _reload_live_engine(dataset_id=dataset_id)

    except Exception as e:
        progress.stop()
        print(f"[Live CSV Ingestion Error] {e}")
        # Committed batches remain in the database after a failure/cancel, so
        # cached live responses for this dataset must not survive them.
        try:
            from api.server import invalidate_dataset_runtime
            invalidate_dataset_runtime(dataset_id)
        except Exception:
            pass
        ArticleRepository.update_job(
            db, job_id, status="cancelled" if isinstance(e, InterruptedError) else "failed",
            message=str(e) if isinstance(e, InterruptedError) else f"Live CSV ingestion failed: {e}", error=str(e)
        )
        if exec_record_id:
            try:
                from db.pipeline import _finish_monitoring
                _finish_monitoring(db, exec_record_id, resource_monitor, "failed", t_start, 0, 0, {}, error_message=str(e))
            except Exception:
                pass
    finally:
        progress.stop()
        db.close()


class EntityBackfillPayload(BaseModel):
    dataset: Optional[str] = Field("default", description="Live dataset to backfill")
    batch_size: Optional[int] = Field(64, ge=8, le=256, description="Articles per extraction batch")
    limit: Optional[int] = Field(None, ge=1, description="Cap articles processed this run (resumable)")
    force: bool = Field(False, description="Re-extract even rows already on the current version")
    retry_failed: bool = Field(True, description="Include rows whose last extraction failed")
    version: Optional[str] = Field(None, description="Override the extraction version (advanced)")


@compute_control.managed("live")
def _run_entity_backfill_worker(dataset_id: str, job_id: str, batch_size: int,
                                limit: Optional[int], force: bool, retry_failed: bool,
                                version: str):
    """Resumable entity-only backfill.

    Reuses the stored embeddings and never rebuilds HNSW/GIN.  Row locks are
    released before each remote inference call, so no DB transaction is held
    across the network.  A pause/cancel leaves version-mismatched rows in place
    and the next run resumes automatically.
    """
    from db.connection import SessionLocal
    from db.entities import (
        bulk_replace_entities_batch,
        entity_backfill_candidates,
        entity_count_candidates,
        mark_entities_pending,
    )
    from src.entities import (
        EntityExtractionCancelled,
        RemoteEntityWorkerError,
        extraction_text,
        get_entity_extractor,
    )

    db = SessionLocal()
    t_start = time.time()
    resource_monitor = None
    exec_record_id = None
    processed = 0
    failed = 0
    entities_written = 0
    target = 0
    schema = resolve_schema(db, dataset_id)
    set_search_path(db, schema)
    progress = _LiveProgress(job_id, dataset_id, t_start)

    try:
        progress.set(stage="ENTITY", done=0, total=1,
                     detail="Preparing entity backfill (reusing stored embeddings)...")
        progress.start()
        ArticleRepository.update_job(db, job_id, status="processing")
        try:
            from monitoring.resource_monitor import BackgroundResourceMonitor
            resource_monitor = BackgroundResourceMonitor(interval_s=0.5)
            resource_monitor.start()
            exec_rec = MonitoringRepository.create_record(
                db,
                job_type="live_entity_backfill",
                pipeline_version=config.get_pipeline_version(),
                job_id=job_id,
                dataset_id=dataset_id,
                metadata={"batch_size": batch_size, "limit": limit, "force": force,
                          "retry_failed": retry_failed, "entity_version": version,
                          "schema": schema},
            )
            exec_record_id = exec_rec.id
        except Exception as mon_err:
            print(f"[Entity Backfill Monitoring] {mon_err}")

        target = entity_count_candidates(
            db, version=version, force=force, retry_failed=retry_failed)
        if limit:
            target = min(target, int(limit))
        ArticleRepository.update_job(
            db, job_id, total_articles=target, processed_articles=0,
            message=(f"STAGE:ENTITY|Backfilling entities for {target} articles "
                     f"(version {version})..."),
        )
        if target == 0:
            progress.stop()
            ArticleRepository.update_job(
                db, job_id, status="completed",
                message="STAGE:COMPLETE|All articles already have entities on this version.",
            )
            if exec_record_id:
                from db.pipeline import _finish_monitoring
                _finish_monitoring(db, exec_record_id, resource_monitor, "completed",
                                   t_start, 0, 0, {})
            return

        extractor = get_entity_extractor(role="live")
        after_id = None
        while processed < target:
            _check_cancel(job_id)
            want = max(1, min(batch_size, target - processed))
            ids = entity_backfill_candidates(
                db, version=version, limit=want, force=force,
                retry_failed=retry_failed, after_id=after_id)
            if not ids:
                db.commit()
                break
            after_id = ids[-1]
            mark_entities_pending(db, ids, version)
            db.commit()  # release row locks before remote inference

            rows = db.execute(
                text("SELECT id, title, description, body FROM articles "
                     "WHERE id = ANY(:ids)"), {"ids": ids}
            ).mappings().all()
            id_order = [str(r["id"]) for r in rows]
            texts = [extraction_text(r["title"], r["description"], r["body"] or "")
                     for r in rows]
            try:
                batch_entities = extractor.extract(
                    texts,
                    batch_size=max(1, len(texts)),
                    microbatch_size=config.ENTITY_MICROBATCH_SIZE,
                    ids=id_order,
                    cancel_check=lambda: _check_cancel(job_id),
                )
            except (EntityExtractionCancelled, InterruptedError):
                raise
            except RemoteEntityWorkerError as exc:
                # Worker went down; pause cleanly so the user can restart the worker and resume.
                ov = {aid: ("failed", type(exc).__name__) for aid in id_order}
                bulk_replace_entities_batch(db, {aid: [] for aid in id_order},
                                            extraction_version=version, status_overrides=ov)
                db.commit()
                failed += len(id_order)
                raise InterruptedError("Remote entity worker unavailable; paused for resumption.") from exc
            except Exception as exc:  # noqa: BLE001 - per-batch failure, keep going
                ov = {aid: ("failed", type(exc).__name__) for aid in id_order}
                _, fc = bulk_replace_entities_batch(db, {aid: [] for aid in id_order},
                                                    extraction_version=version, status_overrides=ov)
                db.commit()
                failed += fc
            else:
                written, _ = bulk_replace_entities_batch(
                    db, dict(zip(id_order, batch_entities)), extraction_version=version)
                db.commit()
                entities_written += written
            compute_control.batch(job_id)
            processed += len(id_order)
            progress.set(
                done=processed, total=target,
                detail=(f"Extracted entities {processed} / {target} articles "
                        f"({entities_written} entities, {failed} failed)"),
            )

        progress.stop()
        try:
            from api.server import invalidate_dataset_runtime
            invalidate_dataset_runtime(dataset_id)
        except Exception:
            pass
        elapsed = round(time.time() - t_start, 2)
        throughput = round(processed / max(elapsed, 0.001), 1)
        if exec_record_id:
            from db.pipeline import _finish_monitoring
            _finish_monitoring(
                db, exec_record_id, resource_monitor, "completed",
                t_start, processed, failed,
                {"entity_total_ms": elapsed * 1000,
                 "throughput_art_per_sec": throughput},
            )
        ArticleRepository.update_job(
            db, job_id, status="completed", processed_articles=processed,
            message=(f"STAGE:COMPLETE|Entity backfill finished: {processed} articles, "
                     f"{entities_written} entities, {failed} failed in {elapsed}s "
                     f"({throughput} art/s)."),
        )

    except (EntityExtractionCancelled, InterruptedError):
        progress.stop()
        if processed > 0:
            try:
                from api.server import invalidate_dataset_runtime
                invalidate_dataset_runtime(dataset_id)
            except Exception:
                pass
        ArticleRepository.update_job(
            db, job_id, status="paused", processed_articles=processed,
            message=(f"STAGE:PAUSED|Paused at {processed} / {target}. "
                     "Re-run the backfill to resume from here."),
        )
        if exec_record_id:
            try:
                from db.pipeline import _finish_monitoring
                _finish_monitoring(db, exec_record_id, resource_monitor, "partial",
                                   t_start, processed, failed, {},
                                   error_message="paused by user")
            except Exception:
                pass
    except Exception as e:
        progress.stop()
        if processed > 0:
            try:
                from api.server import invalidate_dataset_runtime
                invalidate_dataset_runtime(dataset_id)
            except Exception:
                pass
        print(f"[Entity Backfill Error] {e}")
        ArticleRepository.update_job(
            db, job_id, status="failed", processed_articles=processed,
            message=f"Entity backfill failed: {e}", error=str(e),
        )
        if exec_record_id:
            try:
                from db.pipeline import _finish_monitoring
                _finish_monitoring(db, exec_record_id, resource_monitor, "failed",
                                   t_start, processed, failed, {}, error_message=str(e))
            except Exception:
                pass
    finally:
        _clear_cancel(job_id)
        db.close()


@router.post("/entities/backfill")
def start_entity_backfill(payload: EntityBackfillPayload, db: Session = Depends(get_db)):
    """Start (or resume) a resumable, entity-only backfill for one live dataset."""
    if not config.LIVE_ENTITY_EXTRACTION_ENABLED:
        raise HTTPException(
            status_code=409,
            detail="Entity extraction is disabled. Set NEWSREC_LIVE_ENTITY_EXTRACT=1 to enable backfill.",
        )
    target_ds = (payload.dataset or "default").strip()
    _require_live_dataset(db, target_ds)
    _require_idle(db, dataset_id=target_ds)
    schema = resolve_schema(db, target_ds)
    set_search_path(db, schema)
    version = payload.version or config.ENTITY_EXTRACTION_VERSION

    from db.entities import entity_count_candidates
    total = entity_count_candidates(
        db, version=version, force=payload.force, retry_failed=payload.retry_failed)
    if payload.limit:
        total = min(total, int(payload.limit))

    job_id = f"job_entity_{uuid.uuid4().hex[:6]}"
    ArticleRepository.create_job(
        db, job_id=job_id, filename=f"entity_backfill_{target_ds}",
        total_articles=total, pipeline_type="live",
    )
    _clear_cancel(job_id)
    threading.Thread(
        target=copy_context().run,
        args=(_run_entity_backfill_worker, target_ds, job_id,
              payload.batch_size or 64, payload.limit, payload.force,
              payload.retry_failed, version),
        daemon=True,
    ).start()
    return {
        "job_id": job_id,
        "dataset": target_ds,
        "status": "processing",
        "pipeline_type": "live",
        "entity_version": version,
        "candidates": total,
        "message": (f"Started resumable entity backfill for {total} articles in "
                    f"'{target_ds}' (reuses embeddings; no index rebuild)."),
    }


@router.get("/entities/stats")
def entity_storage_stats(dataset: Optional[str] = Query("default"), db: Session = Depends(get_db)):
    """Per-dataset entity coverage, split by ok / no_entities / failed / pending."""
    _require_live_dataset(db, dataset or "default")
    schema = resolve_schema(db, dataset or "default")
    set_search_path(db, schema)
    from db.entities import entity_stats
    try:
        stats = entity_stats(db)
    except Exception as exc:  # noqa: BLE001 - table may not exist yet on an old schema
        raise HTTPException(status_code=503, detail=f"Entity storage unavailable: {type(exc).__name__}")
    return {
        "dataset": dataset or "default",
        "schema": schema,
        "extraction_version": config.ENTITY_EXTRACTION_VERSION,
        "extraction_enabled": config.LIVE_ENTITY_EXTRACTION_ENABLED,
        "ranking_enabled": config.LIVE_ENTITY_RANKING_ENABLED,
        **stats,
    }


@router.post("/entities/backfill/{job_id}/pause")
def pause_entity_backfill(job_id: str, dataset: Optional[str] = Query("default")):
    """Cooperatively pause a running backfill; the job row becomes resumable."""
    _request_cancel(job_id)
    return {"status": "ok", "job_id": job_id,
            "message": "Pause requested; re-run the backfill to resume."}


@router.post("/upload-live-csv", dependencies=[Depends(require_live_models)])
async def upload_live_csv(
    file: UploadFile = File(...),
    dataset: Optional[str] = Query("default"),
    batch_size: Optional[int] = Query(64, ge=16, le=5000),
    db: Session = Depends(get_db),
):
    """
    Pipeline B: Fast Live CSV Batch Ingestion.
    Uploads news articles, cleans them, stores them in PostgreSQL, and encodes 384d BGE dense embeddings.
    Completely skips Cross-Encoder reranking and recommendation table generation.
    """
    target_ds = dataset or "default"
    # Older UI builds offered 1000-5000 here. Accept those requests, but keep
    # worker payloads within the tested 16-256 article range.
    effective_batch_size = min(batch_size or 64, 256)
    _require_live_dataset(db, target_ds)
    _require_idle(db, dataset_id=target_ds)

    safe_filename = Path(file.filename or "articles.csv").name
    if not safe_filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    job_id = f"job_live_csv_{uuid.uuid4().hex[:6]}"
    saved_path = UPLOAD_DIR / f"{job_id}_{safe_filename}"

    size = 0
    with open(saved_path, "wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_LIVE_FILE_SIZE:
                buffer.close()
                saved_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum allowed size is {MAX_LIVE_FILE_SIZE // (1024 * 1024)}MB.",
                )
            buffer.write(chunk)

    schema = resolve_schema(db, target_ds)
    set_search_path(db, schema)
    db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:schema))"), {"schema": schema})
    _require_idle(db, target_ds)
    ArticleRepository.create_job(db, job_id=job_id, filename=safe_filename, pipeline_type="live")
    _clear_cancel(job_id)  # fresh job id; drop any stale cancel marker
    threading.Thread(
        target=copy_context().run,
        args=(_run_live_csv_worker, target_ds, job_id, saved_path, effective_batch_size),
        daemon=True,
    ).start()

    return {
        "job_id": job_id,
        "filename": safe_filename,
        "dataset": target_ds,
        "status": "processing",
        "pipeline_type": "live",
        "batch_size": effective_batch_size,
        "message": f"File uploaded to live dataset '{target_ds}'. Fast embedding pipeline running in background.",
    }



@router.post("/ingest-default", dependencies=[Depends(require_models)])
def ingest_default_dataset(
    limit: Optional[int] = Query(None, description="Max rows to process (e.g. 100 for fast demo)"),
    dataset: Optional[str] = Query("default"),
    db: Session = Depends(get_db)
):
    """
    One-click ingestion of the existing sample dataset into PostgreSQL.
    """
    target_ds = dataset or "default"
    _precompute_strategy(db, target_ds)
    _require_idle(db, dataset_id=target_ds)

    default_csv = Path(__file__).resolve().parent.parent / "data" / "articles_clean_train_80.csv"
    if not default_csv.exists():
        raise HTTPException(status_code=404, detail="Default dataset file not found on server.")

    prefix = "sb_job_demo" if cached_engine is not None and active_engine() is cached_engine else "job_demo"
    job_id = f"{prefix}_{uuid.uuid4().hex[:6]}"
    _launch(db, job_id, "articles_clean_train_80.csv", default_csv, limit=limit,
            dataset_id=target_ds)

    return {
        "job_id": job_id,
        "filename": "articles_clean_train_80.csv",
        "dataset": target_ds,
        "reverse_strategy": "cached",
        "status": "processing",
        "message": f"Started ingestion of sample dataset into PostgreSQL (limit={limit or 'all'})."
    }



@router.get("/jobs/{job_id}")
def get_job_status(job_id: str, dataset: Optional[str] = Query(None), db: Session = Depends(get_db)):
    """Poll progress of an ingestion job for the Editor progress bar."""
    # 1. Target dataset if provided
    if dataset:
        schema = resolve_schema(db, dataset)
        set_search_path(db, schema)
        job = ArticleRepository.get_job(db, job_id)
        if job:
            return {**job.to_dict(), "inference_device": job_cancel.device(job.id)}

    # 2. Check public schema
    set_search_path(db, "public")
    job = ArticleRepository.get_job(db, job_id)
    if job:
        return {**job.to_dict(), "inference_device": job_cancel.device(job.id)}

    # 3. Check all other registered dataset schemas
    try:
        schemas = db.execute(text("SELECT schema_name FROM public.datasets WHERE schema_name != 'public'")).fetchall()
        for (sch,) in schemas:
            if not sch:
                continue
            set_search_path(db, str(sch))
            job = ArticleRepository.get_job(db, job_id)
            if job:
                return {**job.to_dict(), "inference_device": job_cancel.device(job.id)}
    except Exception:
        pass

    raise HTTPException(status_code=404, detail="Job not found")


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, dataset: Optional[str] = Query(None), db: Session = Depends(get_db)):
    """Cancel or reset a running/stuck ingestion job."""
    def try_cancel(sch: str):
        set_search_path(db, sch)
        j = db.query(IngestionJob).filter_by(id=job_id).with_for_update().first()
        if j and j.reverse_strategy == "cached":
            if j.status not in ("pending", "processing"):
                raise HTTPException(status_code=409, detail="This job has already finished.")
            j.error = job_cancel.REQUESTED
            db.commit()
            return j
        if j and j.status in ("pending", "processing"):
            # Tell the live daemon thread to stop at its next chunk/batch. A DB
            # flag alone never stopped the worker — it kept embedding for minutes.
            _request_cancel(job_id)
            j.status = "failed"
            j.error = "Canceled by user request."
            j.message = "Job manually stopped."
            db.commit()
            return j
        return None

    if dataset:
        cancelled = try_cancel(resolve_schema(db, dataset))
        if cancelled:
            return {"status": "ok", "job_id": job_id, "message": "Cancellation requested"}

    cancelled = try_cancel("public")
    if cancelled:
        return {"status": "ok", "job_id": job_id, "message": "Cancellation requested"}

    try:
        schemas = db.execute(text("SELECT schema_name FROM public.datasets WHERE schema_name != 'public'")).fetchall()
        for (sch,) in schemas:
            cancelled = try_cancel(str(sch))
            if cancelled:
                return {"status": "ok", "job_id": job_id, "message": "Cancellation requested"}
    except Exception:
        pass

    return {"status": "ok", "job_id": job_id, "message": "Job updated or already finished"}


@router.post("/jobs/reset-stuck")
def reset_stuck_jobs(db: Session = Depends(get_db)):
    """Reset all pending/processing jobs across all schemas."""
    total = ArticleRepository.fail_orphaned_jobs(db)
    return {"status": "ok", "reset_count": total}


@router.get("/jobs")
def list_jobs(
    limit: int = 10,
    dataset: Optional[str] = Query("default"),
    pipeline_type: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):
    """List recent ingestion jobs (upload history) plus an aggregate summary for the Editor dashboard."""
    schema = resolve_schema(db, dataset)
    set_search_path(db, schema)
    jobs = ArticleRepository.list_recent_jobs(db, limit=limit, pipeline_type=pipeline_type)
    summary = ArticleRepository.get_ingestion_summary(db)
    # Central telemetry is joined by both dataset and job, never by job ID alone.
    identity = DatasetRepository.get_dataset_identity(db, dataset or "default")
    timings = {}
    reverse_estimates = {}
    if jobs and identity:
        rows = db.execute(text("""
            SELECT job_id, stage_timings, metadata_json FROM public.execution_records
            WHERE dataset_id = :dataset AND job_id = ANY(:jobs)
            ORDER BY started_at ASC
        """), {"dataset": identity["id"], "jobs": [j.id for j in jobs]}).mappings()
        for row in rows:
            try:
                timings[row["job_id"]] = json.loads(row["stage_timings"] or "{}")
                metadata = json.loads(row["metadata_json"] or "{}")
                if isinstance(metadata, dict) and "reverse_estimate_seconds" in metadata:
                    reverse_estimates[row["job_id"]] = metadata["reverse_estimate_seconds"]
            except (TypeError, ValueError):
                pass
    return {
        "jobs": [{**j.to_dict(), "stage_timings": timings.get(j.id, {}),
                  "reverse_estimate_seconds": reverse_estimates.get(j.id)} for j in jobs],
        "summary": summary,
        "dataset": dataset or "default",
        "pipeline_type": pipeline_type,
    }


@router.get("/recommendations/{article_id}")
def get_precomputed_recs(
    article_id: str,
    limit: int = 10,
    diversify: bool = True,
    dataset: Optional[str] = Query("default"),
    db: Session = Depends(get_db),
):
    """
    Ultra-fast sub-5ms endpoint: retrieves precomputed top-10 recommendations directly
    from PostgreSQL article_recommendations table with complete 7-item evaluation evidence.
    Supports diversify=True (MMR diversified) and diversify=False (Pure relevance rank).
    """
    identity = DatasetRepository.get_dataset_identity(db, dataset or "default")
    if not identity:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if identity["pipeline_type"] != "cached":
        raise HTTPException(status_code=422, detail="Select a cached dataset with saved recommendations.")
    set_search_path(db, identity["schema_name"])
    source_art = db.query(Article).filter(Article.id == article_id).first()
    source_dict = source_art.to_dict() if source_art else None
    recs = ArticleRepository.get_precomputed_recommendations(db, article_id, limit=limit, diversify=diversify)
    enrich_recommendation_evidence(source_dict, recs)

    return {
        "article_id": article_id,
        "source_article": source_dict,
        "source": "postgresql_precomputed",
        "dataset": dataset or "default",
        "diversify": diversify,
        "count": len(recs),
        "recommendations": recs,
        "current_pipeline_version": config.get_pipeline_version(),
        "requires_recompute": any(r.get("pipeline_version") != config.get_pipeline_version() for r in recs),
        "scoring_metadata": {
            "weights": {
                "rerank": config.WEIGHT_RERANK,
                "bm25": config.WEIGHT_BM25,
                "dense": config.WEIGHT_DENSE,
            },
            "mmr": {
                "lambda": config.MMR_LAMBDA,
                "theta": config.MMR_THETA,
                "top_k": config.TOP_K,
                "applied": bool(diversify),
            },
            "boost_caps": {
                "editorial": 1.40,
                "section_focused": getattr(config, "SECTION_BOOST_FOCUSED", 1.100),
                "section_umbrella": getattr(config, "SECTION_BOOST_UMBRELLA", 1.020),
                "subsection_focused": getattr(config, "SUBSECTION_BOOST_FOCUSED", 1.050),
                "subsection_umbrella": getattr(config, "SUBSECTION_BOOST_UMBRELLA", 1.020),
                "popularity": config.POPULARITY_BOOST_MULT,
                "recency_max": getattr(config, "RECENCY_MAX_BOOST_MULT", 1.040),
            },
            "agreement_bounds": {"min": -0.03, "max": 0.03, "additive": True},
            "pipeline_version": config.get_pipeline_version(),
        },
    }



@router.post("/clear")
def clear_database(dataset: Optional[str] = Query("default"), db: Session = Depends(get_db)):
    """
    Clears all stored articles, precomputed recommendations, and ingestion jobs from PostgreSQL.
    Allows editor to reset and start completely fresh from scratch.
    """
    try:
        identity = DatasetRepository.get_dataset_identity(db, dataset or "default")
        if not identity:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        set_search_path(db, identity["schema_name"])
        stats = ArticleRepository.clear_all_data(db)
        from api.server import invalidate_dataset_runtime
        invalidate_dataset_runtime(identity["id"])

        return {
            "status": "success",
            "message": "Database cleared successfully. All tables reset.",
            "deleted": stats
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear database: {str(e)}")


@router.post("/reload")
def reload_engine():
    """Trigger reload of in-memory engine from PostgreSQL articles."""
    if config.USE_NEURAL_MODELS:
        require_models()
    try:
        _reload_live_engine()
        return {"status": "success", "message": "In-memory engine synchronized with PostgreSQL."}
    except Exception as e:
        return {"status": "error", "message": str(e)}


class ManualArticlePayload(BaseModel):
    title: str = Field(..., min_length=3, description="Article headline")
    description: Optional[str] = Field("", description="Summary or lead")
    body: str = Field(..., min_length=10, description="Full story content")
    section: Optional[str] = Field("india", description="Primary category")
    subsection: Optional[str] = Field("", description="Subcategory or topic tag")
    date: Optional[str] = Field(None, description="Publish date ISO string")
    url: Optional[str] = Field("", description="Canonical article URL")
    image: Optional[str] = Field("", description="Article lead image URL")
    is_live: Optional[bool] = Field(False, description="Whether article is a live blog")
    page_views: Optional[int] = Field(0, ge=0, description="Initial page views")
    unique_users: Optional[int] = Field(0, ge=0, description="Initial unique users")
    premium: Optional[bool] = Field(False, description="Paywalled / premium article")
    linked_ids: Optional[Any] = Field([], description="Editorially linked article IDs")
    dataset: Optional[str] = Field("default", description="Target dataset")
    precompute_recommendations: Optional[bool] = Field(True, description="Precompute top-10 recs")
    reverse_push: Optional[bool] = Field(True, description="Update matching older articles")


@router.post("/articles/manual", dependencies=[Depends(require_models)])
def add_manual_article(payload: ManualArticlePayload, db: Session = Depends(get_db)):
    """
    Ingests a single article published manually through the Editor Studio:
    1. Validates and runs through clean_dataframe() ensuring all token budgets & normalizations.
    2. Encodes embedding vector (384d).
    3. Upserts article into PostgreSQL database in the targeted dataset.
    4. Computes top-10 precomputed recommendations against the corpus.
    5. Optionally runs reverse-push for existing articles that match the new article.
    6. Triggers live in-memory search engine reload.
    7. Emits an execution record for centralised performance monitoring.
    """
    target_ds = (payload.dataset or "default").strip()
    reverse_strategy = _precompute_strategy(db, target_ds)
    _require_idle(db, dataset_id=target_ds)
    schema = resolve_schema(db, target_ds)
    set_search_path(db, schema)

    t_start = time.perf_counter()
    snap_start = take_snapshot()

    title = payload.title.strip()
    body = payload.body.strip()
    if not title or not body:
        raise HTTPException(status_code=400, detail="Title and body cannot be empty.")

    date_val = payload.date
    if not date_val:
        date_val = pd.Timestamp.now(tz="UTC").isoformat()

    raw_row = {
        "title": title,
        "description": (payload.description or "").strip(),
        "body": body,
        "section": (payload.section or "india").strip().lower(),
        "subsection": (payload.subsection or "").strip().lower(),
        "date": date_val,
        "url": (payload.url or "").strip(),
        "image": (payload.image or "").strip(),
        "is_live": bool(payload.is_live),
        "page_views": int(payload.page_views or 0),
        "unique_users": int(payload.unique_users or 0),
        "premium": bool(payload.premium or False),
        "linked_ids": payload.linked_ids or [],
    }

    try:
        clean_df = clean_dataframe(pd.DataFrame([raw_row]))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to clean article: {e}")

    r = clean_df.iloc[0]
    art_id = str(r["id"])

    # 1. Upsert article record into PostgreSQL (targeted schema)
    row_dict = {
        "id": art_id,
        "title": str(r["title"]),
        "description": str(r["description"]),
        "body": str(r["body"]),
        "section": str(r["section"]),
        "subsection": str(r["subsection"]),
        "date": r["date"].to_pydatetime() if pd.notna(r["date"]) else None,
        "url": str(r["url"]),
        "image": str(r["image"]),
        "is_live": bool(r["is_live"]),
        "premium": bool(r.get("premium", False)),
        "page_views": int(r["page_views"]),
        "unique_users": int(r["unique_users"]),
        "linked_ids": json_ids(r["linked_ids"]),
        "text_embed": str(r["text_embed"]),
        "text_bm25": str(r["text_bm25"]),
        "text_rerank": str(r["text_rerank"]),
        "embed_token_count": int(r.get("embed_token_count", 0)),
        "rerank_token_count": int(r.get("rerank_token_count", 0)),
        "is_truncated": bool(r.get("is_truncated", False)),
        "recipe_version": str(r.get("recipe_version", config.TEXT_RECIPE_VERSION)),
    }
    ArticleRepository.bulk_upsert_articles_fast(db, [row_dict])

    # 2. Compute 384d dense vector embedding
    try:
        embedder = get_embedder(role="live")
        vector = embedder.encode([str(r["text_embed"])], normalize_embeddings=True)[0]
        ArticleRepository.bulk_set_embeddings(db, [art_id], [vector])
    except Exception as e:
        print(f"[Manual Article] Embedding generation failed: {e}")

    # 3. Precompute recommendations & reverse-push
    recs = []
    refreshed_infos = []
    if payload.precompute_recommendations:
        try:
            records, emb, id_to_pos = _load_full_corpus(db)
            if art_id in id_to_pos and len(records) > 1:
                idx = id_to_pos[art_id]
                bm25 = BM25Index(records)
                reranker = Reranker()
                max_views = max((rec.get("page_views") or 0 for rec in records), default=1)
                max_date = max((rec.get("date") for rec in records if rec.get("date") is not None), default=None)

                result = _precompute_for_article(
                    idx, records, bm25, reranker, emb, max_views, max_date,
                    config.N_RETRIEVE, config.PRECOMPUTE_CANDIDATES,
                    include_candidate_cache=True,
                )
                recs, cands = result[:2]
                ArticleRepository.replace_candidate_cache(db, art_id, result[2])
                cands = result[3]
                if recs:
                    ArticleRepository.save_recommendations(db, art_id, recs)

                if payload.reverse_push and cands:
                    refreshed_infos = _reverse_push_cached(
                        db, [idx], {idx: cands}, records, emb, bm25, reranker,
                        max_views, max_date, {art_id}, id_to_pos
                    )
                    refreshed_infos = refreshed_infos[0]
                db.commit()
        except Exception as e:
            print(f"[Manual Article] Precomputation failed: {e}")

    # 4. Trigger live search engine reload for this dataset
    try:
        _reload_live_engine(dataset_id=target_ds)
    except Exception as e:
        print(f"[Manual Article] Live engine reload failed: {e}")

    # 5. Record monitoring telemetry
    dur_ms = round((time.perf_counter() - t_start) * 1000, 2)
    snap_end = take_snapshot()
    try:
        exec_rec = MonitoringRepository.create_record(
            db,
            job_type="manual_ingestion",
            pipeline_version=config.get_pipeline_version(),
            dataset_id=target_ds,
            articles_total=1,
            metadata={"article_id": art_id, "title": title, "schema": schema},
        )
        MonitoringRepository.close_record(
            db,
            exec_rec.id,
            status="completed",
            duration_ms=dur_ms,
            articles_success=1,
            articles_failed=0,
            resource_summary={
                "cpu_start_pct": snap_start.cpu_percent,
                "cpu_peak_pct": snap_end.cpu_percent,
                "ram_start_mb": snap_start.ram_rss_mb,
                "ram_peak_mb": snap_end.ram_rss_mb,
                "ram_end_mb": snap_end.ram_rss_mb,
                "gpu_available": snap_end.gpu_available,
                "gpu_peak_mem_mb": snap_end.gpu_memory_used_mb,
            },
            stage_timings={"total_ms": dur_ms, "recs_count": len(recs)},
        )
    except Exception as mon_err:
        print(f"[Manual Article Monitoring] {mon_err}")

    return {
        "status": "success",
        "message": f"Article '{art_id}' successfully published and processed.",
        "article_id": art_id,
        "article": {
            "id": art_id,
            "title": str(r["title"]),
            "section": str(r["section"]),
            "subsection": str(r["subsection"]),
            "date": r["date"].isoformat() if pd.notna(r["date"]) else None,
            "page_views": int(r["page_views"]),
            "is_live": bool(r["is_live"]),
            "url": str(r["url"]),
        },
        "recommendations_count": len(recs),
        "refreshed_old_articles": len(refreshed_infos),
        "refreshed_articles_summary": [
            f"{info['id']}: {info['title'][:40]}..." for info in refreshed_infos[:5]
        ],
    }


class ManualLiveArticlePayload(BaseModel):
    title: str = Field(..., min_length=3, description="Article headline")
    description: Optional[str] = Field("", description="Summary or lead")
    body: str = Field(..., min_length=10, description="Full story content")
    section: Optional[str] = Field("india", description="Primary category")
    subsection: Optional[str] = Field("", description="Subcategory or topic tag")
    date: Optional[str] = Field(None, description="Publish date ISO string")
    url: Optional[str] = Field("", description="Canonical article URL")
    image: Optional[str] = Field("", description="Article lead image URL")
    is_live: Optional[bool] = Field(False, description="Whether article is a live blog")
    page_views: Optional[int] = Field(0, ge=0, description="Initial page views")
    unique_users: Optional[int] = Field(0, ge=0, description="Initial unique users")
    premium: Optional[bool] = Field(False, description="Paywalled / premium article")
    linked_ids: Optional[Any] = Field([], description="Editorially linked article IDs")
    dataset: Optional[str] = Field("default", description="Target dataset")


def _store_manual_live_article(db: Session, row: dict) -> tuple[str, float]:
    """Publish the vector and entity state together, without holding locks during inference."""
    from db.entities import bulk_replace_entities_batch
    from src.entities import extraction_text, get_entity_extractor

    aid = row["id"]
    predictions = []
    failure = None
    entity_ms = 0.0
    if config.LIVE_ENTITY_EXTRACTION_ENABLED:
        started = time.perf_counter()
        content = extraction_text(row["title"], row["description"], row["body"])
        try:
            predictions, = get_entity_extractor(role="live").extract([content], ids=[aid])
        except Exception as exc:
            # A usable vector can go live while backfill retries this article.
            failure = type(exc).__name__
        entity_ms = (time.perf_counter() - started) * 1000

    _, reusable = _live_reusable_signals(db, [row])
    ArticleRepository.bulk_upsert_articles_fast(db, [row], commit=False)
    if aid in reusable:
        status = "reused"
    elif config.LIVE_ENTITY_EXTRACTION_ENABLED:
        count, _ = bulk_replace_entities_batch(
            db, {aid: predictions}, status_overrides={aid: ("failed", failure)} if failure else None,
        )
        status = "failed" if failure else ("ok" if count else "no_entities")
    else:
        status = "disabled"
    db.commit()
    return status, round(entity_ms, 2)


@router.post("/articles/manual-live", dependencies=[Depends(require_live_models)])
def add_manual_live_article(payload: ManualLiveArticlePayload, db: Session = Depends(get_db)):
    """
    Pipeline B: Fast Single Article Live Ingestion.
    Stores story signals, a 384d BGE embedding and GLiNER results in PostgreSQL.
    Completely skips Cross-Encoder reranking and precomputed recommendation tables.
    Uses ``clean_dataframe_live`` so no reranker text is tokenised either.
    """
    target_ds = (payload.dataset or "default").strip()
    _require_live_dataset(db, target_ds)
    _require_idle(db, dataset_id=target_ds)
    schema = resolve_schema(db, target_ds)
    set_search_path(db, schema)

    t_start = time.perf_counter()
    snap_start = take_snapshot()

    title = payload.title.strip()
    body = payload.body.strip()
    if not title or not body:
        raise HTTPException(status_code=400, detail="Title and body cannot be empty.")

    date_val = payload.date
    if not date_val:
        date_val = pd.Timestamp.now(tz="UTC").isoformat()

    raw_row = {
        "title": title,
        "description": (payload.description or "").strip(),
        "body": body,
        "section": (payload.section or "india").strip().lower(),
        "subsection": (payload.subsection or "").strip().lower(),
        "date": date_val,
        "url": (payload.url or "").strip(),
        "image": (payload.image or "").strip(),
        "is_live": bool(payload.is_live),
        "page_views": int(payload.page_views or 0),
        "unique_users": int(payload.unique_users or 0),
        "premium": bool(payload.premium or False),
        "linked_ids": payload.linked_ids or [],
    }

    try:
        clean_df = clean_dataframe_live(pd.DataFrame([raw_row]))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to clean article: {e}")

    r = clean_df.iloc[0]
    art_id = str(r["id"])

    row_dict = {
        "id": art_id,
        "title": str(r["title"]),
        "description": str(r["description"]),
        "body": str(r["body"]),
        "section": str(r["section"]),
        "subsection": str(r["subsection"]),
        "date": r["date"].to_pydatetime() if pd.notna(r["date"]) else None,
        "url": str(r["url"]),
        "image": str(r["image"]),
        "is_live": bool(r["is_live"]),
        "premium": bool(r.get("premium", False)),
        "page_views": int(r["page_views"]),
        "unique_users": int(r["unique_users"]),
        "linked_ids": json_ids(r["linked_ids"]),
        "text_embed": str(r["text_embed"]),
        "text_bm25": str(r["text_bm25"]),
        "text_rerank": str(r["text_rerank"]),
        "embed_token_count": int(r.get("embed_token_count", 0)),
        "rerank_token_count": int(r.get("rerank_token_count", 0)),
        "is_truncated": bool(r.get("is_truncated", False)),
        "recipe_version": str(r.get("recipe_version", config.TEXT_RECIPE_VERSION)),
    }

    # Generate 384d dense vector embedding before inserting for atomic storage
    embed_started = time.perf_counter()
    try:
        embedder = get_embedder(role="live")
        vectors = np.asarray(embedder.encode([row_dict["text_embed"]], normalize_embeddings=True),
                             dtype=np.float32)
        if (vectors.shape != (1, config.EMBEDDING_DIM)
                or not np.isfinite(vectors).all() or not vectors.any()):
            raise ValueError("Invalid Live embedding")
        row_dict["embedding"] = vectors[0].tolist()
    except Exception as e:
        raise HTTPException(status_code=503, detail="Live embedding failed. Article was not saved.") from e

    embed_ms = round((time.perf_counter() - embed_started) * 1000, 2)
    entity_status, entity_ms = _store_manual_live_article(db, row_dict)

    try:
        _reload_live_engine(dataset_id=target_ds)
    except Exception as e:
        print(f"[Manual Live Article] Live engine reload failed: {e}")

    dur_ms = round((time.perf_counter() - t_start) * 1000, 2)
    snap_end = take_snapshot()
    try:
        exec_rec = MonitoringRepository.create_record(
            db,
            job_type="live_manual_ingestion",
            pipeline_version=config.get_pipeline_version(),
            dataset_id=target_ds,
            articles_total=1,
            metadata={"article_id": art_id, "title": title, "schema": schema, "entity_status": entity_status},
        )
        MonitoringRepository.finish_record(
            db,
            exec_rec.id,
            status="partial" if entity_status == "failed" else "completed",
            duration_ms=dur_ms,
            articles_success=1,
            articles_failed=0,
            error_message="Entity extraction failed. Retry with backfill." if entity_status == "failed" else None,
            resource_summary={
                "cpu_start_pct": snap_start.cpu_percent,
                "ram_start_mb": snap_start.ram_mb,
                "ram_end_mb": snap_end.ram_mb,
                "gpu_available": snap_end.gpu_available,
            },
            stage_timings={"total_ms": dur_ms, "embed_ms": embed_ms, "entity_ms": entity_ms},
        )
    except Exception as mon_err:
        print(f"[Manual Live Monitoring] {mon_err}")

    return {
        "status": "success",
        "pipeline_type": "live",
        "message": f"Article '{art_id}' successfully ingested and embedded for live retrieval.",
        "entity_status": entity_status,
        "article_id": art_id,
        "article": {
            "id": art_id,
            "title": str(r["title"]),
            "section": str(r["section"]),
            "subsection": str(r["subsection"]),
            "date": r["date"].isoformat() if pd.notna(r["date"]) else None,
            "page_views": int(r["page_views"]),
            "is_live": bool(r["is_live"]),
            "url": str(r["url"]),
        },
        "duration_ms": dur_ms,
    }
