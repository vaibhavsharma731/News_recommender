"""
End-to-end ingestion and precomputation pipeline:
CSV -> Cleaning -> PostgreSQL -> Dense Embeddings (pgvector) -> BM25 + pgvector Hybrid Retrieval (RRF Top 30) -> Cross-Encoder Rerank -> News Boosts & MMR -> Top 10 Recommendations with Reasons
"""
import io
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Optional, List, Union, Dict, Any
import numpy as np
import pandas as pd

import config
from .connection import SessionLocal, resolve_schema, set_search_path, reset_search_path
from sqlalchemy.orm import Session
from . import job_cancel
from .models import Article, ArticleRecommendation, IngestionJob
from .repository import ArticleRepository
from src.retrieval import BM25Index, tokenize, reciprocal_rank_fusion, select_quota_candidates
from src.model_registry import get_embedder
from src.reranker import Reranker
from src.data_loader import clean_dataframe
from src.calibration import ConfidenceCalibrator
from src.evidence import build_evidence_reason, evaluate_signal_agreement, extract_shared_entities
from src.scoring import blend, boost_parts, json_ids, linked_set, mmr

from monitoring.stage_timer import PipelineTracer, sanitize_log_message

# Monitoring — imported lazily; never breaks the pipeline if unavailable
try:
    from monitoring.resource_monitor import BackgroundResourceMonitor, take_snapshot
    from db.monitoring_repository import MonitoringRepository
    _MONITORING_OK = True
except Exception:
    _MONITORING_OK = False


def _fmt_eta(seconds: float) -> str:
    seconds = int(max(0, seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def _titles_summary(items, limit: int = 4) -> str:
    """'"Title A", "Title B" (+3 more)' for a list of {"id","title"} dicts."""
    titles = [a["title"] for a in items[:limit] if a.get("title")]
    if not titles:
        return ""
    more = f" (+{len(items) - len(titles)} more)" if len(items) > len(titles) else ""
    return ", ".join(f"\u201c{t[:45]}\u201d" for t in titles) + more


def _focused_query(row, bm25) -> str:
    """
    The query used to represent an article when searching for its neighbours:
    its title tokens plus its 15 most distinctive (highest-IDF) body terms.
    Shared by single-article precompute and by the reverse-push so both use
    exactly the same notion of "what this article is about".
    """
    title_toks = tokenize(str(row["title"]))
    body_toks = tokenize(f"{row['description']} {row['body']}")
    top_terms = sorted(set(body_toks), key=lambda t: -bm25.idf.get(t, 0.0))[:15]
    return " ".join(title_toks + top_terms)


def _load_full_corpus(db):
    """
    Load EVERY stored article (already-existing + just-ingested) into pipeline
    records plus an aligned 384-d embedding matrix.

    Doing this is what lets a newly uploaded article retrieve neighbours from the
    whole database instead of only from the batch it arrived in.
    """
    arts = db.query(Article).order_by(Article.date.desc().nulls_last()).all()
    records = ArticleRepository.corpus_rows(arts)
    dim = config.EMBEDDING_DIM
    vectors = [a.embedding if a.embedding is not None else [0.0] * dim for a in arts]
    emb = np.asarray(vectors, dtype=np.float32) if vectors else np.zeros((0, dim), dtype=np.float32)
    return records, emb, {r["id"]: pos for pos, r in enumerate(records)}


def _rank_and_build(
    source_row, cand_positions, rerank_vec, records, emb, bm25,
    bm25_all, dense_all, bm25_query, bm25_pos_of, dense_pos_of,
    max_views, max_date, current_ver, self_bm25: float = None,
):
    """
    Blend -> boosts -> MMR -> calibration -> evidence rows.

    The single ranking implementation, called by BOTH the forward precompute and
    the reverse push. ``bm25_pos_of`` / ``dense_pos_of`` map a
    corpus position to its real rank so an agreement signal is never invented.
    """
    relevance, bm25_norm, dense_norm = blend(
        rerank_vec, bm25_all, dense_all, cand_positions, self_bm25=self_bm25)

    parts = [
        boost_parts(
            source_row, records[c], max_views, max_date,
            bm25_rank=bm25_pos_of.get(c),
            dense_rank=dense_pos_of.get(c),
            rerank_score=float(rerank_vec[i]) if rerank_vec is not None else None,
        )
        for i, c in enumerate(cand_positions)
    ]
    domain_mults = np.array([p.get("domain_multiplier", p.get("total", 1.0)) for p in parts])
    agreement_adjs = np.array([p.get("agreement_adjustment", 0.0) for p in parts])
    boosted = (relevance * domain_mults) + agreement_adjs

    # Relevance order before diversity: what every rank shift is measured against.
    raw_order = list(np.argsort(-boosted))
    raw_rank = {i: r + 1 for r, i in enumerate(raw_order)}

    # A pool of TOP_K or fewer needs no diversity pass: relevance order is final.
    order = raw_order if len(cand_positions) <= config.TOP_K else mmr(
        boosted, emb[cand_positions] @ emb[cand_positions].T, config.TOP_K)

    # Real cross-encoder rank among the candidates
    if rerank_vec is not None and len(rerank_vec) > 0:
        ce_order = list(np.argsort(-np.asarray(rerank_vec, dtype=float)))
        ce_pos_of = {cand_idx: r + 1 for r, cand_idx in enumerate(ce_order)}
    else:
        ce_pos_of = {}

    calibrator = ConfidenceCalibrator()
    linked = linked_set(source_row)
    recs = []
    for rank, rel in enumerate(order, start=1):
        pos = cand_positions[rel]
        cand_id = str(records[pos]["id"])
        unboosted = float(np.clip(relevance[rel], 0.0, 1.0))
        nxt = float(np.clip(relevance[order[rank]], 0.0, 1.0)) if rank < len(order) else None
        raw = float(rerank_vec[rel])

        # Real corpus ranks for the agreement signals.
        bm25_pos, dense_pos = bm25_pos_of.get(pos), dense_pos_of.get(pos)
        ce_pos = ce_pos_of.get(rel)
        agree, _ = evaluate_signal_agreement(bm25_pos, dense_pos, raw, rerank_rank=ce_pos)
        conf = calibrator.calibrate(unboosted, next_score=nxt, agreement_count=agree)

        recs.append({
            "recommended_article_id": cand_id,
            "rank": rank,
            "rank_raw": raw_rank.get(rel, rank),
            "score": conf["calibrated_prob"],
            "boosted_score": round(float(boosted[rel]), 4),
            "rerank_score": round(raw, 6),
            "pipeline_version": current_ver,
            "method": "neural_hybrid_rerank",
            "reason": build_evidence_reason(
                source_row, records[pos], bm25, bm25_pos, dense_pos, raw,
                editorial_link=(cand_id in linked), confidence_info=conf,
                scores={
                    "blend": unboosted,
                    "bm25_norm": float(bm25_norm[rel]),
                    "dense_norm": float(dense_norm[rel]),
                    "unboosted_confidence": calibrator.predict_probability(unboosted),
                    "boost_items": parts[rel],
                    "boosted_raw": float(boosted[rel]),
                },
                rank_raw=raw_rank.get(rel, rank), final_rank=rank,
                cand_pos=pos, bm25_query=bm25_query,
                cosine=float(dense_all[pos]),
                rerank_rank=ce_pos,
            ),
        })
    return recs


def _precompute_for_article(
    idx, records, bm25, reranker, emb, max_views, max_date, n_retrieve, n_cand,
    include_candidate_cache: bool = False,
):
    """
    Compute the top recommendations for ONE article against the full corpus.

    Returns ``(recs, candidates)`` by default. When ``include_candidate_cache`` is
    true it returns ``(recs, candidates, cache_rows, dense_reverse_candidates)``.
      * recs       -> rows ready for persistence (each carries a raw rerank_score)
      * candidates -> the fused candidate positions, reused by the reverse-push
                      so we know which existing articles this one is close to.
    """
    row = records[idx]

    # A. Keyword candidates. The query string is kept so the evidence card can
    # show which terms actually matched (bm25_term_hits).
    bm25_query = _focused_query(row, bm25)
    bm25_scores = bm25.scores(bm25_query)
    self_bm25 = float(bm25_scores[idx])
    bm25_scores[idx] = -np.inf
    bm25_rank = [
        int(p) for p in np.argsort(-bm25_scores)[:n_retrieve] if bm25_scores[p] > 1e-9
    ]

    # B. Semantic candidates
    dense_scores = emb @ emb[idx]
    dense_scores[idx] = -np.inf
    dense_rank = [int(p) for p in np.argsort(-dense_scores)[:n_retrieve] if p != idx]

    # C. Quota-based candidate generation -> top-N candidates for the cross-encoder.
    # Uses configurable RRF, Dense-only, and BM25-only quotas from config.py.
    cands = select_quota_candidates(
        bm25_rank,
        dense_rank,
        n_cand=n_cand,
        k_rrf=config.RRF_K,
        rrf_quota=config.CANDIDATE_RRF_QUOTA,
        dense_quota=config.CANDIDATE_DENSE_QUOTA,
        bm25_quota=config.CANDIDATE_BM25_QUOTA,
        strong_dense_cutoff=config.CANDIDATE_STRONG_DENSE_CUTOFF,
        strong_bm25_cutoff=config.CANDIDATE_STRONG_BM25_CUTOFF,
    )
    if not cands:
        return ([], [], [], []) if include_candidate_cache else ([], [])

    # D. Cross-encoder reranking (article-to-article: 50/50 budget split)
    rerank_scores = np.asarray(
        reranker.score_pairs(
            row["text_rerank"],
            [records[c]["text_rerank"] for c in cands],
            is_search=False,
            batch_size=32,
        ),
        dtype=np.float32,
    )

    # E-H. Blend -> boosts -> MMR -> gate -> evidence.
    recs = _rank_and_build(
        row, cands, rerank_scores, records, emb, bm25, bm25_scores, dense_scores,
        bm25_query,
        {c: i + 1 for i, c in enumerate(bm25_rank)},
        {c: i + 1 for i, c in enumerate(dense_rank)},
        max_views, max_date, config.get_pipeline_version(),
        self_bm25=self_bm25,
    )
    if not include_candidate_cache:
        return recs, cands

    bm25_pos = {c: i + 1 for i, c in enumerate(bm25_rank)}
    dense_pos = {c: i + 1 for i, c in enumerate(dense_rank)}
    cache_rows = [{
        "article_id": str(row["id"]),
        "candidate_article_id": str(records[c]["id"]),
        "bm25_score": float(bm25_scores[c]),
        "dense_score": float(dense_scores[c]),
        "rerank_score": float(rerank_scores[i]),
        "bm25_rank": bm25_pos.get(c),
        "dense_rank": dense_pos.get(c),
        "self_bm25": self_bm25,
        "pipeline_version": config.get_pipeline_version(),
    } for i, c in enumerate(cands)]
    # Reverse discovery is deliberately dense-only and bounded to the same 20
    # positions as the reranker shortlist. It is a fast semantic gate, while the
    # directed cross-encoder score remains the admission-quality signal.
    return recs, cands, cache_rows, dense_rank[:n_cand]


def _reverse_push_cached(
    db, new_positions, candidate_map, records, emb, bm25, reranker,
    max_views, max_date, new_id_set, id_to_pos, progress_cb=None,
):
    """Incrementally update old lists from their persisted reranked shortlists.

    Reuse version-compatible neural pair scores and refresh keyword scores only
    for the bounded pool. Historical retrieval ranks are not current corpus ranks
    and are deliberately omitted from agreement scoring. Missing caches seed from
    published results; a forward rebuild is needed to restore a full shortlist.
    """
    reverse = defaultdict(list)
    for npos in new_positions:
        for cpos in candidate_map.get(npos, []):
            if str(records[cpos]["id"]) not in new_id_set:
                reverse[cpos].append(npos)
    if not reverse:
        return [], 0, 0

    current_ver = config.get_pipeline_version()
    refreshed, reused_pairs, scored_pairs = [], 0, 0
    total = len(reverse)
    report_every = max(1, total // 12)

    for done, (opos, new_neighbors) in enumerate(reverse.items(), start=1):
        if progress_cb and (done % report_every == 0 or done == total):
            progress_cb(done, total, str(records[opos].get("title", "")))

        old_id = str(records[opos]["id"])
        cached = ArticleRepository.get_candidate_cache(db, old_id)
        cached = [row for row in cached if row.get("pipeline_version") == current_ver]
        if not cached:
            # Treat the published top-10 as the bounded prior cache below. A later
            # full forward recompute upgrades it to the complete cached shortlist.
            cached = []
            for row in ArticleRepository.get_precomputed_rows(db, old_id, limit=config.TOP_K):
                pos = id_to_pos.get(str(row["recommended_article_id"]))
                if pos is None:
                    continue
                cached.append({
                    "candidate_article_id": str(row["recommended_article_id"]),
                    "bm25_score": 0.0, "dense_score": float(emb[opos] @ emb[pos]),
                    "rerank_score": row.get("rerank_score") if row.get("pipeline_version") == current_ver else None, "bm25_rank": None,
                    "dense_rank": None, "self_bm25": 1.0,
                    "pipeline_version": row.get("pipeline_version"),
                })

        cand_positions, rerank_scores, bm25_values, dense_values = [], [], [], []
        bm25_ranks, dense_ranks, seen = {}, {}, set()
        self_bm25 = 1.0
        for row in cached:
            pos = id_to_pos.get(str(row["candidate_article_id"]))
            if pos is None or pos == opos or pos in seen:
                continue
            seen.add(pos)
            cand_positions.append(pos)
            rerank_scores.append(row.get("rerank_score"))
            bm25_values.append(float(row.get("bm25_score") or 0.0))
            dense_values.append(float(row.get("dense_score") or 0.0))
            self_bm25 = float(row.get("self_bm25") or self_bm25)

        # A breaking-news source can be a dense neighbour of many articles in the
        # same upload. Keep the reverse pool bounded before invoking the
        # cross-encoder, selecting the strongest directional cosine matches.
        incoming = [p for p in dict.fromkeys(new_neighbors) if p != opos and p not in seen]
        incoming.sort(key=lambda p: float(emb[opos] @ emb[p]), reverse=True)
        incoming = incoming[:config.N_CANDIDATES]
        bm25_query = _focused_query(records[opos], bm25)
        # IDF changes as the corpus grows. Refresh exact keyword scores for this
        # small pool, including the source's normalization denominator.
        fresh_bm25 = bm25.scores_for_positions(bm25_query, [opos] + cand_positions + incoming)
        self_bm25 = float(fresh_bm25.get(opos, 0.0))
        bm25_values = [float(fresh_bm25.get(p, 0.0)) for p in cand_positions]
        incoming_bm25 = fresh_bm25
        for npos in incoming:
            seen.add(npos)
            cand_positions.append(npos)
            rerank_scores.append(None)
            bm25_values.append(float(incoming_bm25.get(npos, 0.0)))
            dense_values.append(float(emb[opos] @ emb[npos]))

        missing = [i for i, score in enumerate(rerank_scores) if score is None]
        if missing:
            scored = reranker.score_pairs(
                records[opos]["text_rerank"],
                [records[cand_positions[i]]["text_rerank"] for i in missing],
                is_search=False, batch_size=32,
            )
            for index, score in zip(missing, scored):
                rerank_scores[index] = float(score)
            scored_pairs += len(missing)
        reused_pairs += len(cand_positions) - len(missing)
        if not cand_positions:
            continue

        # Shared scoring only indexes candidate positions. Sparse mappings avoid
        # allocating and zeroing two corpus-sized arrays for every old source.
        bm25_all, dense_all = {}, {}
        for i, pos in enumerate(cand_positions):
            bm25_all[pos] = bm25_values[i]
            dense_all[pos] = dense_values[i]
        rerank_vec = np.asarray(rerank_scores, dtype=np.float32)
        recs = _rank_and_build(
            records[opos], cand_positions, rerank_vec, records, emb, bm25,
            bm25_all, dense_all, bm25_query, bm25_ranks, dense_ranks,
            max_views, max_date, current_ver, self_bm25=self_bm25,
        )
        ArticleRepository.save_recommendations(db, old_id, recs, commit=False)

        # Preserve published (including diversity-selected) candidates before
        # filling the reserve with the highest neural scores.
        published = {str(r["recommended_article_id"]) for r in recs}
        keep = [i for i, p in enumerate(cand_positions) if str(records[p]["id"]) in published]
        keep += [int(i) for i in np.argsort(-rerank_vec) if int(i) not in keep]
        keep = keep[:config.N_CANDIDATES]
        cache_rows = [{
            "article_id": old_id,
            "candidate_article_id": str(records[cand_positions[i]]["id"]),
            "bm25_score": float(bm25_values[i]),
            "dense_score": float(dense_values[i]),
            "rerank_score": float(rerank_vec[i]),
            "bm25_rank": bm25_ranks.get(cand_positions[i]),
            "dense_rank": dense_ranks.get(cand_positions[i]),
            "self_bm25": self_bm25,
            "pipeline_version": current_ver,
        } for i in keep]
        ArticleRepository.replace_candidate_cache(db, old_id, cache_rows)
        refreshed.append({"id": old_id, "title": str(records[opos].get("title", ""))})
    return refreshed, reused_pairs, scored_pairs


# ─── Monitoring helper ───────────────────────────────────────────────────────

def _finish_monitoring(
    db, record_id: str, resource_monitor, status: str,
    t_job_perf: float, articles_success: int, articles_failed: int,
    stage_ms: dict, error_message: str = None, **extra_counts,
) -> None:
    """Write final monitoring record using monotonic elapsed duration."""
    if not _MONITORING_OK or not record_id:
        return
    try:
        if resource_monitor:
            resource_monitor.stop()
            rs = resource_monitor.get_summary()
        else:
            rs = {}
        duration_ms = (time.perf_counter() - t_job_perf) * 1000.0
        MonitoringRepository.finish_record(
            db,
            record_id=record_id,
            status=status,
            duration_ms=duration_ms,
            articles_success=articles_success,
            articles_failed=articles_failed,
            resource_summary=rs,
            stage_timings=stage_ms,
            error_message=error_message,
            **extra_counts,
        )
    except Exception as e:
        try:
            db.rollback()
        except Exception:
            pass
        print(f"[Monitoring] Could not close record: {e}")


# ─── Main pipeline ───────────────────────────────────────────────────────────

def run_ingestion_pipeline(
    csv_source: Union[str, Path, io.BytesIO],
    job_id: str,
    limit: Optional[int] = None,
    recompute_all_recommendations: bool = False,
    dataset_id: str = "default",
):
    """
    CSV -> clean -> PostgreSQL -> embeddings -> full-corpus BM25+dense -> RRF -> rerank
        -> boosts -> MMR -> top-10 saved.
    """
    control = db = SessionLocal()
    data_connection = None
    from .dataset_repository import DatasetRepository

    t_job = time.perf_counter()
    _stage_ms = {"rerank_ms": 0.0, "reverse_ms": 0.0, "reverse_articles": 0}
    exec_record_id = None
    resource_monitor = None
    tracer = None
    n = 0
    failed = 0
    dup_count = 0
    emb_count = 0
    recs_saved = 0
    rev_count = 0

    try:
        schema_name = resolve_schema(db, dataset_id)
        set_search_path(db, schema_name)
        ds_meta = DatasetRepository.get_dataset(db, dataset_id) or {}
        DatasetRepository.precompute_strategy(db, dataset_id)
        reverse_strategy = "cached"
        _stage_ms.update(reverse_strategy="cached", cached_maintenance_version=2)

        def upd(**kw):
            if data_connection is not None and kw.get("status") == "completed":
                job_cancel.check(db, job_id, lock=True)
                ArticleRepository.update_job(db, job_id, **kw)
                data_connection.commit()
                from api.server import invalidate_dataset_runtime
                invalidate_dataset_runtime(dataset_id)
            else:
                if data_connection is not None:
                    job_cancel.check(control, job_id)
                ArticleRepository.update_job(control, job_id, **kw)

        current_version = config.get_pipeline_version()
        upd(pipeline_version=current_version)

        src_filename = Path(csv_source).name if isinstance(csv_source, (str, Path)) else "upload.csv"

        if _MONITORING_OK:
            try:
                resource_monitor = BackgroundResourceMonitor(interval_s=0.5)
                resource_monitor.start()
                exec_rec = MonitoringRepository.create_record(
                    db,
                    job_type="ingestion",
                    pipeline_version=current_version,
                    job_id=job_id,
                    dataset_id=dataset_id,
                    dataset_name=ds_meta.get("name") or dataset_id,
                    pipeline_type="cached",
                    source_filename=src_filename,
                    execution_target="remote" if config.REMOTE_MODEL_URL else "cpu",
                    config_snapshot={
                        "batch_size": 32,
                        "n_retrieve": config.N_RETRIEVE,
                        "n_candidates": config.N_CANDIDATES,
                        "top_k": config.TOP_K,
                        "recompute_all": recompute_all_recommendations,
                        "limit": limit,
                    },
                    model_versions={
                        "embedding": config.EMBEDDING_MODEL,
                        "reranker": config.RERANKER_MODEL,
                    },
                    metadata={
                        "dataset_id": dataset_id,
                        "schema_name": schema_name,
                        "recompute_all": recompute_all_recommendations,
                        "limit": limit,
                        "reverse_strategy": reverse_strategy,
                    },
                )
                exec_record_id = exec_rec.id
                tracer = PipelineTracer(control, exec_record_id, planned_stages=[
                    ("csv_parsing", 1),
                    ("validation_and_cleaning", 2),
                    ("article_storage", 3),
                    ("embedding_generation", 4),
                    ("bm25_index_build", 5),
                    ("forward_rerank_and_scoring", 6),
                    ("reverse_candidate_updates", 7),
                    ("transaction_commit", 8),
                ])
            except Exception as mon_err:
                db.rollback()
                if resource_monitor:
                    resource_monitor.stop()
                    resource_monitor = None
                print(f"[Monitoring] Could not open record: {mon_err}")

        data_connection = control.get_bind().connect()
        data_connection.begin()
        db = Session(bind=data_connection, join_transaction_mode="rollback_only")
        set_search_path(db, schema_name)

        last_job = db.query(IngestionJob).filter(
            IngestionJob.status == "completed",
            IngestionJob.id != job_id
        ).order_by(IngestionJob.created_at.desc()).first()

        stale_rows = db.query(ArticleRecommendation.id).filter(
            (ArticleRecommendation.pipeline_version != current_version) |
            ArticleRecommendation.pipeline_version.is_(None)
        ).first()
        if stale_rows or (last_job and last_job.pipeline_version != current_version):
            if not recompute_all_recommendations:
                recompute_all_recommendations = True

        # 1. Parse CSV
        upd(status="processing", message="STAGE:PARSE|Parsing and validating CSV records...")
        if tracer:
            tracer.start_stage("csv_parsing", message="Reading CSV source")
        raw_df = pd.read_csv(csv_source)
        if limit and limit > 0:
            raw_df = raw_df.head(limit)
        if tracer:
            _stage_ms["parse_ms"] = round(tracer.finish_stage("csv_parsing", articles_processed=len(raw_df)), 1)
        upd(
            total_articles=len(raw_df),
            message=f"STAGE:CLEAN|Cleaning and normalizing {len(raw_df)} articles...",
        )

        # 2. Clean records
        if tracer:
            tracer.start_stage("validation_and_cleaning", message="Deduplicating and composing text recipes")
        df = clean_dataframe(raw_df)
        n = len(df)
        dup_count = max(0, len(raw_df) - n)
        if n == 0:
            if tracer:
                tracer.finish_stage("validation_and_cleaning", status="failed", articles_processed=0)
            raise ValueError("CSV contained no usable articles.")
        if tracer:
            _stage_ms["clean_ms"] = round(tracer.finish_stage(
                "validation_and_cleaning", articles_processed=n,
                extra={"raw_rows": len(raw_df), "duplicates_dropped": dup_count},
            ), 1)

        records = df.to_dict("records")
        ids = [str(r["id"]) for r in records]

        existing_rows = db.query(Article.id, Article.text_embed, Article.embedding).filter(
            Article.id.in_(ids)
        ).all()
        existing_map = {r[0]: (r[1], r[2]) for r in existing_rows}

        existing_recs = db.query(ArticleRecommendation.article_id).filter(
            ArticleRecommendation.article_id.in_(list(existing_map.keys())),
            ArticleRecommendation.pipeline_version == current_version
        ).distinct().all()
        has_current_recs_set = {r[0] for r in existing_recs}

        new_ids = set(ids) - set(existing_map.keys())
        changed_ids = {
            r["id"] for r in records
            if r["id"] in existing_map and existing_map[r["id"]][0] != r["text_embed"]
        }
        needs_emb_ids = new_ids | changed_ids | {
            aid for aid, (txt, emb_) in existing_map.items() if emb_ is None
        }
        ArticleRepository.invalidate_candidate_pairs(db, list(changed_ids))

        val_summary = (
            f"{len(raw_df)} parsed -> {len(df)} unique articles "
            f"({dup_count} dupes dropped, {len(new_ids)} new, {len(changed_ids)} modified, "
            f"{len(existing_map) - len(changed_ids)} unchanged)"
        )
        upd(total_articles=n, message=f"STAGE:STORAGE|Validation: {val_summary}. Saving to DB...")

        # 3. Persist articles
        if tracer:
            tracer.start_stage("article_storage", message=f"Upserting {n} articles")
        ArticleRepository.bulk_upsert_articles_fast(db, [{
            "id": str(r["id"]),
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
        } for r in records])
        if tracer:
            _stage_ms["storage_ms"] = round(tracer.finish_stage(
                "article_storage", articles_processed=n, batch_count=max(1, (n + 499) // 500),
                extra={"new_articles": len(new_ids), "updated_articles": len(changed_ids)},
            ), 1)

        # 4. Build and persist embeddings
        if needs_emb_ids:
            if tracer:
                tracer.start_stage("embedding_generation", message=f"Encoding {len(needs_emb_ids)} articles")
            upd(message=f"STAGE:EMBEDDING|Embedding {len(needs_emb_ids)} articles (skipping {len(ids) - len(needs_emb_ids)} unchanged)...")
            embedder = get_embedder()
            emb_records = [r for r in records if r["id"] in needs_emb_ids]
            emb_ids = [r["id"] for r in emb_records]
            emb_texts = [r["text_embed"] for r in emb_records]

            chunks, chunk_size, t0_emb, emb_batches = [], 128, time.perf_counter(), 0
            for i in range(0, len(emb_texts), chunk_size):
                if data_connection is not None:
                    job_cancel.check(control, job_id)
                chunks.append(job_cancel.model_call(job_id, embedder, embedder.encode,
                    emb_texts[i:i + chunk_size],
                    batch_size=32,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ))
                emb_batches += 1
                done_emb = min(i + chunk_size, len(emb_texts))
                eta = (time.perf_counter() - t0_emb) / done_emb * (len(emb_texts) - done_emb)
                upd(
                    processed_articles=int(0.40 * done_emb),
                    message=f"STAGE:EMBEDDING|Embedded {done_emb}/{len(emb_texts)} articles (ETA {_fmt_eta(eta)})...",
                )
                if tracer:
                    tracer.maybe_record_resource_sample(take_snapshot().to_dict())
            emb = np.vstack(chunks).astype(np.float32)
            ArticleRepository.bulk_set_embeddings(db, emb_ids, emb)
            emb_count = len(emb_ids)
            if tracer:
                _stage_ms["embedding_ms"] = round(tracer.finish_stage(
                    "embedding_generation", articles_processed=emb_count, batch_count=emb_batches,
                    extra={"skipped_unchanged": len(ids) - emb_count, "batch_size": 32},
                ), 1)
        else:
            upd(message="STAGE:EMBEDDING|All embeddings up-to-date. Skipped embedding step.")
            _stage_ms["embedding_ms"] = 0.0
            if tracer:
                tracer.skip_stage("embedding_generation", reason="All articles already have current embeddings")

        _stage_ms["embedding_articles"] = emb_count
        if emb_count and _stage_ms["embedding_ms"] > 0:
            _stage_ms["embed_ms_per_article"] = round(_stage_ms["embedding_ms"] / emb_count, 2)

        # 5. Build FULL-corpus BM25 index
        upd(message="STAGE:INDEX|Building full-corpus BM25 index...")
        if tracer:
            tracer.start_stage("bm25_index_build", message="Loading corpus and building BM25 index")
        full_records, full_emb, id_to_pos = _load_full_corpus(db)
        n_total = len(full_records)
        bm25 = BM25Index(full_records)
        if tracer:
            _stage_ms["index_ms"] = round(tracer.finish_stage(
                "bm25_index_build", articles_processed=n_total, extra={"corpus_size": n_total},
            ), 1)
        _stage_ms["corpus_size"] = n_total

        new_id_set = set(ids)
        if recompute_all_recommendations:
            target_positions = list(range(n_total))
        else:
            needs_recs_ids = new_ids | changed_ids | (set(ids) - has_current_recs_set)
            target_positions = [id_to_pos[i] for i in needs_recs_ids if i in id_to_pos]

        new_or_changed_positions = [id_to_pos[i] for i in (new_ids | changed_ids) if i in id_to_pos]

        if not target_positions and not new_or_changed_positions:
            if tracer:
                tracer.skip_stage("forward_rerank_and_scoring", reason="Recommendations already current")
                tracer.skip_stage("reverse_candidate_updates", reason="No new or modified articles")
                tracer.start_stage("transaction_commit")
            upd(
                status="completed",
                processed_articles=n,
                refreshed_articles=0,
                message=f"STAGE:COMPLETE|All {n} articles and recommendations already up-to-date ({val_summary}).",
            )
            if tracer:
                tracer.finish_stage("transaction_commit", articles_processed=n)
                _stage_ms.update(tracer.stage_timings())
            if exec_record_id:
                _finish_monitoring(
                    control, exec_record_id, resource_monitor, "completed",
                    t_job, n, 0, _stage_ms,
                    articles_total=n, duplicates_skipped=dup_count,
                    embeddings_generated=emb_count, recommendations_saved=0, reverse_updates_committed=0,
                )
            return job_id

        # 6a. Rerank candidates and save recommendations
        upd(message="STAGE:RERANK|Loading cross-encoder...")
        if tracer:
            tracer.start_stage("forward_rerank_and_scoring", message=f"Scoring {len(target_positions)} target articles")
        reranker = Reranker()
        if data_connection is not None:
            reranker.score_pairs = job_cancel.tracked_scorer(job_id, reranker, control)

        max_views = int(max((r["page_views"] for r in full_records), default=0)) or 1
        max_date = max((r["date"] for r in full_records if pd.notna(r["date"])), default=None)
        n_retrieve = min(config.N_RETRIEVE, max(n_total - 1, 0))
        n_cand = min(config.N_CANDIDATES, max(n_total - 1, 0))

        candidate_map: Dict[int, List[int]] = {}
        reverse_seen: set = set()
        track_reverse = (not recompute_all_recommendations) and config.INCREMENTAL_RECOMMENDATIONS
        failed, t0_rerank = 0, time.perf_counter()
        total_targets = max(len(target_positions), 1)
        pairs_scored_forward = 0

        for done, pos in enumerate(target_positions, start=1):
            if data_connection is not None:
                job_cancel.check(control, job_id)
            try:
                recs, cands, cache_rows, reverse_candidates = _precompute_for_article(
                    pos, full_records, bm25, reranker, full_emb,
                    max_views, max_date, n_retrieve, n_cand,
                    include_candidate_cache=True,
                )
                pairs_scored_forward += len(cands)
            except InterruptedError:
                raise
            except Exception as art_err:
                failed += 1
                recs, cands, cache_rows, reverse_candidates = [], [], [], []
                print(f"[Pipeline] Skipped article {full_records[pos]['id']}: {art_err}")

            if recs:
                ArticleRepository.save_recommendations(db, str(full_records[pos]["id"]), recs, commit=False)
                recs_saved += len(recs)
            if cache_rows:
                ArticleRepository.replace_candidate_cache(db, str(full_records[pos]["id"]), cache_rows)
            candidate_map[pos] = reverse_candidates
            if track_reverse:
                for cpos in reverse_candidates:
                    if str(full_records[cpos]["id"]) not in new_id_set:
                        reverse_seen.add(cpos)

            if done % config.PRECOMPUTE_COMMIT_EVERY == 0 or done == total_targets:
                per = (time.perf_counter() - t0_rerank) / done
                eta = per * (total_targets - done)
                est_rev = len(reverse_seen)
                if track_reverse:
                    if done < total_targets:
                        est_rev = int(round(est_rev * total_targets / done))
                    eta += per * est_rev
                eta_txt = f"ETA {_fmt_eta(eta)}"
                if track_reverse and est_rev:
                    eta_txt += f" (incl. ~{_fmt_eta(per * est_rev)} reverse)"
                upd(
                    processed_articles=int(0.40 * n + 0.55 * n * done / total_targets),
                    message=(f"STAGE:RERANK|Precomputed {done}/{total_targets} ({per:.1f}s/article, {eta_txt})"),
                )
                if tracer:
                    tracer.maybe_record_resource_sample(take_snapshot().to_dict())
        db.commit()
        if tracer:
            _stage_ms["rerank_ms"] = round(tracer.finish_stage(
                "forward_rerank_and_scoring",
                articles_processed=len(target_positions),
                batch_count=pairs_scored_forward,
                extra={
                    "recommendations_saved": recs_saved,
                    "failed": failed,
                    "model_version": config.RERANKER_MODEL,
                },
            ), 1)
        _stage_ms["rerank_articles"] = len(target_positions)
        _stage_ms["rerank_failed"] = failed
        if len(target_positions) > 0 and _stage_ms["rerank_ms"] > 0:
            _stage_ms["rerank_ms_per_article"] = round(_stage_ms["rerank_ms"] / len(target_positions), 2)

        # 6b. Reverse pass
        refreshed_infos: List[Dict[str, Any]] = []
        if track_reverse and new_or_changed_positions:
            rev_total = len(reverse_seen)
            upd(message=f"STAGE:REVERSE|Re-scoring {rev_total} existing article(s) affected by this upload...")
            if tracer:
                tracer.start_stage("reverse_candidate_updates", message=f"Examining {rev_total} reverse candidates")
            t_rev = time.perf_counter()

            def _rev_progress(done_rev, total_rev, title):
                snippet = (title[:48] + "\u2026") if len(title) > 48 else title
                per_rev = (time.perf_counter() - t_rev) / max(done_rev, 1)
                eta_rev = per_rev * (total_rev - done_rev)
                upd(
                    processed_articles=int(0.95 * n + 0.05 * n * done_rev / max(total_rev, 1)),
                    message=f"STAGE:REVERSE|Re-scoring existing articles ({done_rev}/{total_rev}, ETA {_fmt_eta(eta_rev)}) \u2014 checking \u201c{snippet}\u201d...",
                )

            refreshed_infos, reused_pairs, scored_pairs = _reverse_push_cached(
                db, new_or_changed_positions, candidate_map, full_records, full_emb, bm25,
                reranker, max_views, max_date, new_id_set, id_to_pos,
                progress_cb=_rev_progress,
            )
            _stage_ms["reverse_reused_pairs"] = reused_pairs
            _stage_ms["reverse_scored_pairs"] = scored_pairs
            db.commit()
            rev_count = len(refreshed_infos)
            if tracer:
                _stage_ms["reverse_ms"] = round(tracer.finish_stage(
                    "reverse_candidate_updates",
                    articles_processed=rev_total,
                    batch_count=scored_pairs,
                    extra={
                        "existing_examined": rev_total,
                        "recommendation_sets_committed": rev_count,
                        "reused_pairs": reused_pairs,
                        "scored_pairs": scored_pairs,
                    },
                ), 1)
            _stage_ms["reverse_articles"] = rev_count
            _stage_ms["reverse_strategy"] = reverse_strategy
            upd(refreshed_articles=rev_count)
            if refreshed_infos:
                upd(message=f"STAGE:REVERSE|Updated precomputed recommendations for {rev_count} existing article(s): {_titles_summary(refreshed_infos)}")
            else:
                upd(message="STAGE:REVERSE|No existing articles needed refreshing for this upload.")
        else:
            if tracer:
                tracer.skip_stage("reverse_candidate_updates", reason="Disabled for full recompute or no changed articles")

        # 7. Atomic transaction commit & job completion
        note = f" ({failed} skipped)" if failed else ""
        extra_msg = f" Reverse-updated {rev_count} existing article(s): {_titles_summary(refreshed_infos)}." if refreshed_infos else ""
        if tracer:
            tracer.start_stage("transaction_commit", message="Committing transaction and invalidating caches")
        upd(
            status="completed",
            processed_articles=n,
            refreshed_articles=rev_count,
            message=(f"STAGE:COMPLETE|Processed {n} articles{note} in {_fmt_eta(time.perf_counter() - t_job)} "
                     f"using cached reverse maintenance.{extra_msg}"),
        )
        if tracer:
            tracer.finish_stage("transaction_commit", articles_processed=n, extra={"recs_saved": recs_saved, "reverse_committed": rev_count})
            _stage_ms.update(tracer.stage_timings())
        if exec_record_id:
            _finish_monitoring(
                control, exec_record_id, resource_monitor, "completed",
                t_job, n - failed, failed, _stage_ms,
                articles_total=n,
                duplicates_skipped=dup_count,
                embeddings_generated=emb_count,
                recommendations_saved=recs_saved,
                reverse_updates_committed=rev_count,
            )

    except Exception as exc:
        if not isinstance(exc, InterruptedError):
            print(f"[Pipeline Error] {traceback.format_exc()}")
        final_status = "cancelled" if isinstance(exc, InterruptedError) else "failed"
        safe_err = sanitize_log_message(str(exc), 1500)
        try:
            if data_connection is not None:
                data_connection.rollback()
            control.rollback()
            if tracer:
                tracer.abort_running_stages(status=final_status)
            ArticleRepository.update_job(
                control,
                job_id,
                status=final_status,
                message="Upload cancelled and rolled back." if isinstance(exc, InterruptedError) else "Processing encountered an error",
                error=safe_err,
            )
        except Exception as inner:
            print(f"[Pipeline] Could not record failure: {inner}")
        if exec_record_id:
            try:
                _finish_monitoring(
                    control, exec_record_id, resource_monitor,
                    final_status,
                    t_job, max(n - failed, 0), failed, _stage_ms,
                    error_message=safe_err,
                    articles_total=n,
                    duplicates_skipped=dup_count,
                    embeddings_generated=emb_count,
                    recommendations_saved=recs_saved,
                    reverse_updates_committed=rev_count,
                )
            except Exception:
                pass
    finally:
        db.close()
        if data_connection is not None:
            data_connection.close()
            control.close()
        reset_search_path()
        try:
            if isinstance(csv_source, (str, Path)):
                p = Path(csv_source)
                if "uploads" in p.parts and p.exists():
                    p.unlink(missing_ok=True)
        except Exception:
            pass
