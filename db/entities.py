"""Versioned entity persistence for Live datasets.

Entities live next to the per-dataset ``articles`` table in a companion
``article_entities`` table so the core article schema (and the Precompute
pipeline) is untouched.  Reads for a live request are a single ``ANY(:ids)``
query over the bounded candidate pool - never a per-candidate lookup and never
a corpus scan.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from sqlalchemy import text

import config

_SAFE_SCHEMA = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")

ENTITY_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS {schema}.article_entities (
    article_id VARCHAR(100) NOT NULL,
    entity_key VARCHAR(200) NOT NULL,
    surface VARCHAR(200) NOT NULL,
    label VARCHAR(64) NOT NULL,
    score DOUBLE PRECISION NOT NULL DEFAULT 0,
    extraction_version VARCHAR(64) NOT NULL,
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (article_id, label, entity_key)
)
"""


def _safe_schema(schema: str) -> str:
    if not schema or not _SAFE_SCHEMA.fullmatch(schema):
        raise ValueError("Invalid dataset schema")
    return schema


def ensure_entity_table(db, schema: str) -> None:
    safe = _safe_schema(schema)
    db.execute(text(ENTITY_TABLE_DDL.format(schema=safe)))
    db.execute(text(
        f"CREATE INDEX IF NOT EXISTS article_entities_article_idx "
        f"ON {safe}.article_entities (article_id)"
    ))
    db.execute(text(
        f"CREATE INDEX IF NOT EXISTS article_entities_label_key_idx "
        f"ON {safe}.article_entities (label, entity_key)"
    ))
    db.execute(text(
        f"CREATE INDEX IF NOT EXISTS article_entities_key_idx "
        f"ON {safe}.article_entities (entity_key)"
    ))


def bulk_get_entities(db, article_ids: Sequence[str], *, current_only=False) -> dict[str, list[dict]]:
    """Serving reads require successful extraction with the current recipe."""
    ids = [str(x) for x in article_ids if str(x)]
    if not ids:
        return {}
    current = """
        AND extraction_version = :version
        AND EXISTS (
            SELECT 1 FROM articles a WHERE a.id = article_entities.article_id
            AND a.entity_signal_version = :version AND a.entity_extraction_status = 'ok'
        )
    """ if current_only else ""
    rows = db.execute(text(f"""
        SELECT article_id, entity_key, surface, label, score, extraction_version
        FROM article_entities
        WHERE article_id = ANY(:ids) {current}
    """), {"ids": ids, "version": config.ENTITY_EXTRACTION_VERSION}).mappings().all()
    grouped: dict[str, list[dict]] = {aid: [] for aid in ids}
    for row in rows:
        grouped.setdefault(str(row["article_id"]), []).append({
            "entity_key": row["entity_key"],
            "surface": row["surface"],
            "label": row["label"],
            "score": float(row["score"] or 0.0),
            "extraction_version": row["extraction_version"],
        })
    return grouped


def bulk_replace_entities(db, article_id: str, entities: Iterable[dict],
                          extraction_version: str | None = None) -> int:
    """Replace one article's entities atomically (idempotent re-extraction)."""
    version = extraction_version or config.ENTITY_EXTRACTION_VERSION
    payload = []
    seen = set()
    for item in entities or []:
        key = str(item.get("entity_key") or "").strip()
        label = str(item.get("label") or "").strip().lower()
        if not key or not label or (label, key) in seen:
            continue
        seen.add((label, key))
        payload.append({
            "article_id": str(article_id),
            "entity_key": key[:200],
            "surface": str(item.get("surface") or key)[:200],
            "label": label[:64],
            "score": float(item.get("score") or 0.0),
            "extraction_version": version,
        })
    db.execute(text("DELETE FROM article_entities WHERE article_id = :id"),
               {"id": str(article_id)})
    if payload:
        db.execute(text("""
            INSERT INTO article_entities
                (article_id, entity_key, surface, label, score, extraction_version)
            VALUES (:article_id, :entity_key, :surface, :label, :score, :extraction_version)
            ON CONFLICT (article_id, label, entity_key) DO UPDATE
            SET surface = EXCLUDED.surface, score = EXCLUDED.score,
                extraction_version = EXCLUDED.extraction_version, extracted_at = now()
        """), payload)
    return len(payload)


def bulk_replace_entities_batch(
    db,
    entities_by_id: dict[str, Iterable[dict]],
    *,
    extraction_version: str | None = None,
    status_overrides: dict[str, tuple[str, str | None]] | None = None,
) -> tuple[int, int]:
    """Replace entities and update article statuses for a whole batch in 3 SQL statements.

    Returns ``(total_entities_written, failed_count)``.
    """
    version = extraction_version or config.ENTITY_EXTRACTION_VERSION
    status_overrides = status_overrides or {}
    all_ids = [str(aid) for aid in entities_by_id.keys() if str(aid)]
    if not all_ids:
        return 0, 0

    payload: list[dict] = []
    status_rows: list[dict] = []
    failed_count = 0
    for aid in all_ids:
        if aid in status_overrides:
            st, err = status_overrides[aid]
            if st == "failed":
                failed_count += 1
            status_rows.append({
                "id": aid,
                "status": st,
                "version": version,
                "count": 0,
                "error": (str(err)[:500] if err else None),
            })
            continue
        seen: set[tuple[str, str]] = set()
        art_count = 0
        for item in entities_by_id.get(aid) or []:
            key = str(item.get("entity_key") or "").strip()
            label = str(item.get("label") or "").strip().lower()
            if not key or not label or (label, key) in seen:
                continue
            seen.add((label, key))
            art_count += 1
            payload.append({
                "article_id": aid,
                "entity_key": key[:200],
                "surface": str(item.get("surface") or key)[:200],
                "label": label[:64],
                "score": float(item.get("score") or 0.0),
                "extraction_version": version,
            })
        status_rows.append({
            "id": aid,
            "status": "ok" if art_count else "no_entities",
            "version": version,
            "count": art_count,
            "error": None,
        })

    replace_ids = [aid for aid in all_ids if aid not in status_overrides]
    if replace_ids:
        db.execute(text("DELETE FROM article_entities WHERE article_id = ANY(:ids)"),
                   {"ids": replace_ids})
    if payload:
        db.execute(text("""
            INSERT INTO article_entities
                (article_id, entity_key, surface, label, score, extraction_version)
            VALUES (:article_id, :entity_key, :surface, :label, :score, :extraction_version)
            ON CONFLICT (article_id, label, entity_key) DO UPDATE
            SET surface = EXCLUDED.surface, score = EXCLUDED.score,
                extraction_version = EXCLUDED.extraction_version, extracted_at = now()
        """), payload)
    if status_rows:
        db.execute(text("""
            UPDATE articles
            SET entity_extraction_status = :status,
                entity_signal_version = :version,
                entity_count = :count,
                entity_error = :error,
                entity_extracted_at = now()
            WHERE id = :id
        """), status_rows)
    return len(payload), failed_count


def bulk_get_entity_corpus_df(db, entity_keys: Sequence[str], *, corpus_n=None) -> tuple[dict[str, int], int]:
    """Bounded corpus document-frequency lookup for a set of entity keys."""
    keys = sorted({str(k) for k in entity_keys if str(k)})
    if corpus_n is None:
        corpus_n = int(db.execute(text("SELECT COUNT(*) FROM articles")).scalar() or 0)
    if not keys:
        return {}, corpus_n
    rows = db.execute(text("""
        SELECT entity_key, COUNT(DISTINCT article_id) AS df
        FROM article_entities e JOIN articles a ON a.id = e.article_id
        WHERE entity_key = ANY(:keys) AND e.extraction_version = :version
          AND a.entity_signal_version = :version AND a.entity_extraction_status = 'ok'
        GROUP BY entity_key
    """), {"keys": keys, "version": config.ENTITY_EXTRACTION_VERSION}).fetchall()
    return {str(r[0]): int(r[1] or 0) for r in rows}, corpus_n


def set_article_entity_status(db, article_id: str, status: str, *,
                              version: str | None = None, count: int = 0,
                              error: str | None = None) -> None:
    """Record extraction state per article so failed and empty are distinguishable.

    ``status`` is one of ``pending``, ``ok``, ``no_entities`` or ``failed``.
    A zero-entity article is *not* a failure and must never be retried in a loop.
    """
    db.execute(text("""
        UPDATE articles
        SET entity_extraction_status = :status,
            entity_signal_version = :version,
            entity_count = :count,
            entity_error = :error,
            entity_extracted_at = now()
        WHERE id = :id
    """), {"status": status, "version": version or config.ENTITY_EXTRACTION_VERSION,
           "count": int(count), "error": (str(error)[:500] if error else None),
           "id": str(article_id)})


def _candidate_where(force: bool, retry_failed: bool) -> str:
    if force:
        return "TRUE"
    clauses = ["(entity_signal_version IS NULL OR entity_signal_version <> :version)",
               "entity_extraction_status IS NULL", "entity_extraction_status = 'pending'"]
    if retry_failed:
        clauses.append("entity_extraction_status = 'failed'")
    return " OR ".join(clauses)


def entity_backfill_candidates(db, *, version: str, limit: int = 200,
                               force: bool = False, retry_failed: bool = True,
                               after_id: str | None = None) -> list[str]:
    """Resumable, bounded selection.  No embeddings or indexes are touched.

    Mark this page pending and commit before remote inference. Advance by ID
    so a failed, pending or forced first page cannot starve the rest of a job.
    """
    where = _candidate_where(force, retry_failed)
    rows = db.execute(text(f"""
        SELECT id FROM articles
        WHERE ({where}) {"AND id > :after_id" if after_id is not None else ""}
        ORDER BY id
        LIMIT :limit
        FOR UPDATE SKIP LOCKED
    """), {"version": version, "limit": max(1, int(limit)), "after_id": after_id}).fetchall()
    return [str(r[0]) for r in rows]


def entity_count_candidates(db, *, version: str, force: bool = False,
                            retry_failed: bool = True) -> int:
    where = _candidate_where(force, retry_failed)
    row = db.execute(text(f"SELECT COUNT(*) FROM articles WHERE {where}"),
                     {"version": version}).scalar()
    return int(row or 0)


def mark_entities_pending(db, article_ids: Sequence[str], version: str) -> None:
    if not article_ids:
        return
    db.execute(text("""
        UPDATE articles SET entity_extraction_status = 'pending'
        WHERE id = ANY(:ids)
    """), {"ids": [str(x) for x in article_ids]})


def entity_stats(db, version: str | None = None) -> dict:
    version = version or config.ENTITY_EXTRACTION_VERSION
    row = db.execute(text("""
        SELECT
            COUNT(*) AS total,
            COUNT(*) FILTER (WHERE entity_signal_version = :version) AS current_version,
            COUNT(*) FILTER (WHERE entity_signal_version = :version
                              AND entity_extraction_status IN ('ok', 'no_entities')) AS current_complete,
            COUNT(*) FILTER (WHERE entity_signal_version = :version
                              AND entity_extraction_status = 'ok' AND entity_count > 0) AS current_with_entities,
            COUNT(*) FILTER (WHERE entity_extraction_status = 'ok') AS ok,
            COUNT(*) FILTER (WHERE entity_extraction_status = 'no_entities') AS no_entities,
            COUNT(*) FILTER (WHERE entity_extraction_status = 'failed') AS failed,
            COUNT(*) FILTER (WHERE entity_extraction_status = 'pending') AS pending,
            COUNT(*) FILTER (WHERE entity_signal_version = :version
                              AND entity_extraction_status IS NULL) AS extracted_no_status,
            COALESCE(SUM(entity_count), 0) AS entities
        FROM articles
    """), {"version": version}).mappings().first()
    out = dict(row or {})
    out["version"] = version
    return out
