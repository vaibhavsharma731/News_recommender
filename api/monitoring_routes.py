"""
REST API endpoints for Centralised Performance Monitoring and Execution History.
Exposes hardware resource telemetry, per-endpoint latency stats, persistent execution
history with stage waterfalls, events, resource samples, database storage diagnostics,
and pipeline version comparisons.
"""
from __future__ import annotations

import csv
import io
import math
import os
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

import config
from db.connection import SessionLocal, check_db_health, get_db, resolve_schema, set_search_path
from db.dataset_repository import DatasetRepository
from db.monitoring_repository import MonitoringRepository
from monitoring.resource_monitor import take_snapshot
from monitoring.stage_timer import detect_environment_name

router = APIRouter(prefix="/api/monitoring", tags=["monitoring"])

# ─── Segregated Endpoint Latency Buffers (In-Memory Window) ──────────────────
_live_metrics_lock = threading.Lock()
_WINDOW_CAP = 150
_buffers: Dict[str, Deque[Dict[str, Any]]] = {
    "precomputed_serve": deque(maxlen=_WINDOW_CAP),
    "live_recommend": deque(maxlen=_WINDOW_CAP),
    "semantic_search": deque(maxlen=_WINDOW_CAP),
}
_counts: Dict[str, int] = {
    "precomputed_serve": 0,
    "live_recommend": 0,
    "semantic_search": 0,
}
_errors: Dict[str, int] = {
    "precomputed_serve": 0,
    "live_recommend": 0,
    "semantic_search": 0,
}
_obs_started: Dict[str, Optional[str]] = {
    "precomputed_serve": None,
    "live_recommend": None,
    "semantic_search": None,
}


def record_live_query(
    method: str,
    query_type: str,  # "search" or "similar"
    timings: dict,
    query_str: Optional[str] = None,
    article_id: Optional[str] = None,
    source: str = "live",
    dataset_id: str = "default",
    category: Optional[str] = None,
    failed: bool = False,
):
    """Record a request timing measurement under its exact endpoint category."""
    if category in _buffers:
        bucket = category
    elif source == "postgresql" or method == "postgresql_precomputed_rerank":
        bucket = "precomputed_serve"
    elif query_type == "search":
        bucket = "semantic_search"
    else:
        bucket = "live_recommend"

    now_iso = datetime.now(timezone.utc).isoformat()
    stages_ms = timings.get("stages_ms") if isinstance(timings.get("stages_ms"), dict) else {}
    with _live_metrics_lock:
        _counts[bucket] += 1
        if failed:
            _errors[bucket] += 1
        if _obs_started[bucket] is None:
            _obs_started[bucket] = now_iso
        entry = {
            "timestamp": time.time(),
            "timestamp_iso": now_iso,
            "environment": detect_environment_name(),
            "dataset_id": dataset_id or "default",
            "category": bucket,
            "method": method,
            "query_type": query_type,
            "query": query_str[:60] if query_str else None,
            "article_id": article_id,
            "source": source,
            "total_ms": float(timings.get("total_ms") or 0.0),
            "prep_ms": float(timings.get("prep_ms") or timings.get("query_embed_ms") or 0.0),
            "bm25_ms": float(timings.get("bm25_ms") or 0.0),
            "dense_ms": float(timings.get("dense_ms") or 0.0),
            "retrieval_ms": float(timings.get("retrieval_ms") or timings.get("db_lookup_ms") or 0.0),
            "rerank_ms": float(timings.get("rerank_ms") or 0.0),
            "blend_ms": float(timings.get("blend_ms") or 0.0),
            "boosts_ms": float(timings.get("boosts_ms") or stages_ms.get("metadata_boosts") or 0.0),
            "mmr_ms": float(timings.get("mmr_ms") or stages_ms.get("mmr") or 0.0),
            "calibration_ms": float(timings.get("calibration_ms") or stages_ms.get("calibration") or 0.0),
            "throughput_rps": float(timings.get("throughput_rps") or 0.0),
        }
        _buffers[bucket].append(entry)


def _compute_bucket_stats(buf: List[Dict[str, Any]], total_reqs: int, err_count: int, obs_started: Optional[str]) -> dict:
    if not buf:
        return {
            "total_requests": total_reqs,
            "sample_count": 0,
            "error_count": err_count,
            "error_rate_pct": 0.0 if total_reqs == 0 else round((err_count / total_reqs) * 100.0, 2),
            "observation_started_at": obs_started,
            "latest_ms": None,
            "percentiles": {},
            "stage_breakdown_avg_ms": {},
        }

    durations = sorted(q["total_ms"] for q in buf)
    n = len(durations)

    def _pct(p: float) -> float:
        idx = min(int(math.ceil(p * n)) - 1, n - 1)
        return round(durations[max(0, idx)], 2)

    stages = ["prep_ms", "retrieval_ms", "bm25_ms", "dense_ms", "rerank_ms", "blend_ms", "boosts_ms", "mmr_ms", "calibration_ms"]
    avg_stages = {}
    for stg in stages:
        vals = [q.get(stg, 0.0) for q in buf if q.get(stg) is not None and q.get(stg) > 0]
        if vals:
            avg_stages[stg] = round(sum(vals) / len(vals), 2)

    return {
        "total_requests": total_reqs,
        "sample_count": n,
        "error_count": err_count,
        "error_rate_pct": round((err_count / max(total_reqs, 1)) * 100.0, 2),
        "observation_started_at": obs_started,
        "latest_ms": round(buf[-1]["total_ms"], 2),
        "percentiles": {
            "p50_ms": _pct(0.50),
            "p90_ms": _pct(0.90),
            "p95_ms": _pct(0.95),
            "p99_ms": _pct(0.99),
            "min_ms": round(durations[0], 2),
            "max_ms": round(durations[-1], 2),
            "avg_ms": round(sum(durations) / n, 2),
        },
        "stage_breakdown_avg_ms": avg_stages,
    }


# ─── Endpoints ───────────────────────────────────────────────────────────────

@router.get("/resources/current")
def current_resources():
    """
    Point-in-time snapshot of backend process CPU, RAM, GPU (when attached),
    and cumulative process disk counters. Reports None when unavailable.
    """
    snap = take_snapshot()
    data = snap.to_dict()
    data["active_threads"] = threading.active_count()
    data["pid"] = os.getpid()
    data["environment"] = detect_environment_name()
    return data


@router.get("/health")
def system_health(db: Session = Depends(get_db)):
    """Honest operational readiness check separating connection state from loaded models."""
    from src import model_registry

    db_health = check_db_health()
    pg_state = "healthy" if (db_health.get("connected") and db_health.get("pgvector_ready")) else (
        "degraded" if db_health.get("connected") else "unavailable"
    )

    m_details = model_registry.server_models.details()
    remote_url = (getattr(config, "REMOTE_MODEL_URL", "") or "").strip()
    worker_state = "not_configured"
    worker_device = None
    worker_error = None
    if remote_url:
        health = model_registry._remote_health(remote_url)
        if health:
            worker_state = "healthy"
            worker_device = health.get("device")
        else:
            worker_state = "unavailable"
            worker_error = "Remote worker did not respond on /health."

    # Active jobs across registered schemas
    active_jobs = []
    if db_health.get("connected"):
        try:
            schemas = ["public"] + [
                r[0] for r in db.execute(text(
                    "SELECT schema_name FROM public.datasets WHERE schema_name <> 'public'"
                )).fetchall() if r[0]
            ]
            for sch in schemas:
                safe = re.sub(r"[^a-zA-Z0-9_]", "", str(sch))
                if not safe:
                    continue
                exists = db.execute(text("SELECT to_regclass(:t)"), {"t": f"{safe}.ingestion_jobs"}).scalar()
                if not exists:
                    continue
                rows = db.execute(text(f"""
                    SELECT id, filename, pipeline_type, status, total_articles, processed_articles,
                           message, created_at, updated_at
                    FROM {safe}.ingestion_jobs
                    WHERE status IN ('pending', 'processing')
                    ORDER BY created_at DESC
                """)).fetchall()
                for row in rows:
                    active_jobs.append({
                        "job_id": row[0],
                        "schema": safe,
                        "filename": row[1],
                        "pipeline_type": row[2],
                        "status": row[3],
                        "total_articles": row[4] or 0,
                        "processed_articles": row[5] or 0,
                        "message": row[6] or "",
                        "created_at": row[7].isoformat() if row[7] else None,
                        "updated_at": row[8].isoformat() if row[8] else None,
                    })
        except Exception:
            pass

    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "environment": detect_environment_name(),
        "services": {
            "backend": {"status": "healthy"},
            "postgresql": {
                "status": pg_state,
                "database": db_health.get("database"),
                "host": db_health.get("host"),
                "pgvector_ready": bool(db_health.get("pgvector_ready")),
                "error": db_health.get("error"),
            },
            "worker": {
                "status": worker_state,
                "configured": bool(remote_url),
                "device": worker_device,
                "error": worker_error,
            },
            "embedding_model": m_details["embedder"],
            "cross_encoder": m_details["reranker"],
        },
        "active_jobs": active_jobs,
        "active_job_count": len(active_jobs),
    }


@router.get("/events")
def recent_events(limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    """Return real backend execution events and latest pipeline jobs (zero fabricated alerts)."""
    events = MonitoringRepository.list_recent_events(db, limit=limit)
    return {
        "events": [e.to_dict() for e in events],
        "count": len(events),
    }


@router.get("/summary")
def monitoring_summary(db: Session = Depends(get_db)):
    summary = MonitoringRepository.get_summary_stats(db)
    with _live_metrics_lock:
        live_buf = list(_buffers["live_recommend"])
        live_count = _counts["live_recommend"]

    avg_live_ms = round(sum(q["total_ms"] for q in live_buf) / len(live_buf), 2) if live_buf else None
    summary["live_recommendations"] = {
        "total_requests": live_count,
        "recent_window_size": len(live_buf),
        "recent_avg_latency_ms": avg_live_ms,
    }
    summary["current_pipeline_version"] = config.get_pipeline_version()
    summary["embedding_model"] = config.EMBEDDING_MODEL
    summary["reranker_model"] = config.RERANKER_MODEL
    summary["environment"] = detect_environment_name()
    return summary


@router.get("/live/stats")
def live_stats():
    """
    Segregated latency distributions for precomputed serving, live article-to-article
    recommendations, and semantic/hybrid search. Backward-compatible top-level keys
    reflect live_recommend (excluding precomputed serving).
    """
    with _live_metrics_lock:
        snap_bufs = {k: list(v) for k, v in _buffers.items()}
        snap_counts = dict(_counts)
        snap_errors = dict(_errors)
        snap_obs = dict(_obs_started)

    by_endpoint = {
        k: _compute_bucket_stats(snap_bufs[k], snap_counts[k], snap_errors[k], snap_obs[k])
        for k in ("precomputed_serve", "live_recommend", "semantic_search")
    }

    primary = by_endpoint["live_recommend"]
    return {
        "total_requests": primary["total_requests"],
        "window_size": primary["sample_count"],
        "observation_started_at": primary["observation_started_at"],
        "percentiles": primary["percentiles"],
        "stage_breakdown_avg_ms": primary["stage_breakdown_avg_ms"],
        "recent_queries": list(reversed(snap_bufs["live_recommend"][-25:])),
        "by_endpoint": by_endpoint,
        "environment": detect_environment_name(),
    }


@router.get("/records")
def list_execution_records(
    job_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    pipeline_version: Optional[str] = Query(None),
    dataset_id: Optional[str] = Query(None),
    environment: Optional[str] = Query(None),
    pipeline_type: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    offset = (page - 1) * per_page
    records, total = MonitoringRepository.list_records(
        db,
        job_type=job_type,
        status=status,
        pipeline_version=pipeline_version,
        dataset_id=dataset_id,
        environment=environment,
        pipeline_type=pipeline_type,
        start_date=start_date,
        end_date=end_date,
        limit=per_page,
        offset=offset,
    )
    pages = math.ceil(total / per_page) if total > 0 else 1
    return {
        "records": [r.to_dict() for r in records],
        "total": total,
        "page": page,
        "per_page": per_page,
        "pages": pages,
    }


@router.get("/records/{record_id}")
def get_execution_record(record_id: str, db: Session = Depends(get_db)):
    rec = MonitoringRepository.get_record(db, record_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Execution record {record_id} not found")
    stages = MonitoringRepository.get_stages(db, record_id)
    events = MonitoringRepository.get_events(db, record_id)
    samples = MonitoringRepository.get_resource_samples(db, record_id)
    rec_dict = rec.to_dict()
    has_stages = bool(stages) or bool(rec_dict.get("stage_timings"))
    return {
        "record": rec_dict,
        "stages": [s.to_dict() for s in stages],
        "events": [e.to_dict() for e in events],
        "resource_samples": [s.to_dict() for s in samples],
        "stage_telemetry_available": has_stages,
        "telemetry_note": None if has_stages else "Detailed stage measurements were not recorded for this execution.",
    }


@router.get("/records/{record_id}/export")
def export_execution_record(
    record_id: str,
    format: str = Query("json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
):
    payload = get_execution_record(record_id, db)
    if format == "json":
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": f'attachment; filename="{record_id}.json"'},
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    rec = payload["record"]
    writer.writerow(["record_id", "job_type", "dataset_id", "dataset_name", "pipeline_type", "environment", "status", "duration_ms", "articles_total", "articles_success", "articles_failed", "throughput_rps"])
    writer.writerow([
        rec.get("id"), rec.get("job_type"), rec.get("dataset_id"), rec.get("dataset_name"),
        rec.get("pipeline_type"), rec.get("environment"), rec.get("status"), rec.get("duration_ms"),
        rec.get("articles_total"), rec.get("articles_success"), rec.get("articles_failed"), rec.get("throughput_rps"),
    ])
    writer.writerow([])
    writer.writerow(["stage_name", "stage_order", "status", "started_at", "end_at", "duration_ms", "articles_processed", "batch_count", "throughput_rps"])
    for st in payload["stages"]:
        writer.writerow([
            st.get("stage_name"), st.get("stage_order"), st.get("status"), st.get("started_at"),
            st.get("end_at"), st.get("duration_ms"), st.get("articles_processed"), st.get("batch_count"), st.get("throughput_rps"),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{record_id}.csv"'},
    )


@router.get("/comparison")
def compare_executions(
    record_ids: str = Query(..., description="Comma-separated list of record IDs to compare"),
    db: Session = Depends(get_db),
):
    ids = [i.strip() for i in record_ids.split(",") if i.strip()]
    if not ids:
        raise HTTPException(status_code=400, detail="Provide at least one record ID")

    records = []
    for rid in ids:
        rec = MonitoringRepository.get_record(db, rid)
        if rec:
            stages = MonitoringRepository.get_stages(db, rid)
            records.append({
                "record": rec.to_dict(),
                "stages": [s.to_dict() for s in stages],
            })

    if not records:
        raise HTTPException(status_code=404, detail="None of the requested records were found")

    comparison_summary = {
        "count": len(records),
        "durations_ms": {r["record"]["id"]: r["record"]["duration_ms"] for r in records},
        "throughputs_rps": {r["record"]["id"]: r["record"]["throughput_rps"] for r in records},
        "ram_peaks_mb": {r["record"]["id"]: r["record"]["ram_peak_mb"] for r in records},
        "cpu_peaks_pct": {r["record"]["id"]: r["record"]["cpu_peak_pct"] for r in records},
        "gpu_peaks_mem_mb": {r["record"]["id"]: r["record"]["gpu_peak_mem_mb"] for r in records},
        "stage_timings": {r["record"]["id"]: r["record"]["stage_timings"] for r in records},
    }

    return {"records": records, "summary": comparison_summary}


@router.get("/database/storage")
def database_storage(dataset: Optional[str] = Query(None), db: Session = Depends(get_db)):
    """
    Database storage usage & exact coverage resolved for the active dataset schema
    (falling back to registered datasets rather than empty public template tables).
    """
    try:
        db_size_res = db.execute(
            text("SELECT pg_database_size(current_database()), pg_size_pretty(pg_database_size(current_database()))")
        ).fetchone()
        db_size_bytes = db_size_res[0] if db_size_res else 0
        db_size_pretty = db_size_res[1] if db_size_res else "0 bytes"

        all_ds = DatasetRepository.list_datasets(db)
        target_ds = None
        if dataset:
            identity = DatasetRepository.get_dataset_identity(db, dataset)
            target_ds = next((d for d in all_ds if identity and d["id"] == identity["id"]), None)
        if not target_ds and all_ds:
            target_ds = max(all_ds, key=lambda d: int(d.get("article_count") or 0))

        target_schema = target_ds["schema_name"] if target_ds else "public"
        safe_schema = re.sub(r"[^a-zA-Z0-9_]", "", str(target_schema))

        tables_query = text("""
            SELECT
                n.nspname || '.' || c.relname AS table_name,
                GREATEST(c.reltuples::bigint, 0) AS approx_rows,
                pg_total_relation_size(c.oid) AS total_bytes,
                pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size_pretty,
                pg_relation_size(c.oid) AS table_bytes,
                pg_size_pretty(pg_relation_size(c.oid)) AS table_size_pretty,
                pg_indexes_size(c.oid) AS index_bytes,
                pg_size_pretty(pg_indexes_size(c.oid)) AS index_size_pretty
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relkind = 'r'
              AND (
                (n.nspname = :schema AND c.relname IN ('articles', 'article_recommendations', 'recommendation_candidate_cache', 'ingestion_jobs', 'article_story_search', 'article_links'))
                OR (n.nspname = 'public' AND c.relname IN ('datasets', 'execution_records', 'execution_stages', 'execution_events', 'execution_resource_samples'))
              )
            ORDER BY pg_total_relation_size(c.oid) DESC;
        """)
        table_rows = db.execute(tables_query, {"schema": safe_schema}).fetchall()
        tables = [
            {
                "table_name": r[0],
                "approx_rows": int(r[1] or 0),
                "total_bytes": int(r[2] or 0),
                "total_size": r[3],
                "table_bytes": int(r[4] or 0),
                "table_size": r[5],
                "index_bytes": int(r[6] or 0),
                "index_size": r[7],
            }
            for r in table_rows
        ]

        total_articles = sum(int(d.get("article_count") or 0) for d in all_ds) if not dataset else int((target_ds or {}).get("article_count") or 0)
        embedded_articles = sum(int(d.get("embedded_count") or 0) for d in all_ds) if not dataset else int((target_ds or {}).get("embedded_count") or 0)
        total_recs = sum(int(d.get("recommendation_count") or 0) for d in all_ds) if not dataset else int((target_ds or {}).get("recommendation_count") or 0)

        distinct_sources = 0
        set_search_path(db, safe_schema)
        if db.execute(text("SELECT to_regclass(:t)"), {"t": f"{safe_schema}.article_recommendations"}).scalar():
            distinct_sources = int(db.execute(text(f"SELECT count(DISTINCT article_id) FROM {safe_schema}.article_recommendations")).scalar() or 0)

        embed_pct = round((embedded_articles / total_articles * 100), 1) if total_articles > 0 else 0.0
        target_art_cnt = int((target_ds or {}).get("article_count") or 0)
        rec_coverage_pct = round((distinct_sources / target_art_cnt * 100), 1) if target_art_cnt > 0 else 0.0
        total_index_bytes = sum(t["index_bytes"] for t in tables)

        return {
            "database_size_bytes": db_size_bytes,
            "database_size_pretty": db_size_pretty,
            "scope_dataset_id": target_ds["id"] if target_ds else None,
            "scope_schema": safe_schema,
            "total_articles": total_articles,
            "embedded_articles": embedded_articles,
            "embedding_coverage_pct": embed_pct,
            "total_precomputed_recs": total_recs,
            "articles_with_precomputed_recs": distinct_sources,
            "recommendation_coverage_pct": rec_coverage_pct,
            "index_storage_bytes": total_index_bytes,
            "row_count_note": "Table rows are PostgreSQL planner estimates (reltuples); KPI totals above are exact SELECT COUNT(*) queries.",
            "tables": tables,
        }
    except Exception as e:
        return {"error": str(e)}


class RetentionRequest(BaseModel):
    days: int = 90
    keep_job_types: List[str] = [
        "ingestion",
        "live_csv_ingestion",
        "live_preprocessing",
        "manual_ingestion",
        "live_manual_ingestion",
        "recompute",
    ]


@router.post("/cleanup")
def cleanup_old_records(body: RetentionRequest, db: Session = Depends(get_db)):
    deleted_count = MonitoringRepository.delete_old_records(
        db,
        days_older_than=body.days,
        keep_job_types=body.keep_job_types,
    )
    return {
        "status": "success",
        "deleted_records": deleted_count,
        "retention_days": body.days,
        "preserved_types": body.keep_job_types,
    }
