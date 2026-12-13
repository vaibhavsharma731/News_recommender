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
    from src.duplicates import distinct_candidates
    keep = list(distinct_candidates(source_row, range(len(cand_positions)),
                                    lambda i: records[cand_positions[i]]))
    cand_positions = [cand_positions[i] for i in keep]
    rerank_vec = np.asarray(rerank_vec)[keep]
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
                    "algorithm": config.ENGINE_PROFILE,
                    "pipeline_version": current_ver,
                    "reranker": config.RERANKER_MODEL,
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


def _pair_revision(source, target):
    import hashlib
    for row in (source, target):
        if "_rerank_digest" not in row:
            row["_rerank_digest"] = hashlib.sha256(row["text_rerank"].encode()).digest()
    return hashlib.sha256(source["_rerank_digest"] + target["_rerank_digest"]).hexdigest()


def _topk_positions(scores: np.ndarray, k: int) -> list[int]:
    """Top-k positions without sorting the whole corpus.

    ``np.argsort`` is O(n log n) for every source article; on a 600k-row corpus
    that dominates retrieval.  ``argpartition`` is O(n) and the final k-element
    sort restores the exact descending order.  Falls back to argsort when k is
    close to n (partitioning would not help).
    """
    scores = np.asarray(scores)
    n = scores.size
    if k <= 0 or n == 0:
        return []
    k = min(int(k), n)
    if k * 4 >= n:
        return [int(p) for p in np.argsort(-scores)[:k]]
    part = np.argpartition(-scores, k - 1)[:k]
    return [int(p) for p in part[np.argsort(-scores[part], kind="stable")]]


def _prepare_article(idx, records, bm25, emb, n_retrieve, n_cand):
    """Steps A-C for ONE source article: retrieval, quota fusion, dedupe.

    Returns a dict carrying everything the finalize step needs, or ``None``
    when the article has no candidates.  Splitting this out lets the caller
    collect pairs from several articles and rerank them in one HTTP call
    without changing any ranking behaviour.
    """
    row = records[idx]

    # A. Keyword candidates. The query string is kept so the evidence card can
    # show which terms actually matched (bm25_term_hits).
    bm25_query = _focused_query(row, bm25)
    bm25_scores = bm25.scores(bm25_query)
    self_bm25 = float(bm25_scores[idx])
    bm25_scores[idx] = -np.inf
    bm25_rank = [p for p in _topk_positions(bm25_scores, n_retrieve) if bm25_scores[p] > 1e-9]

    # B. Semantic candidates
    dense_scores = emb @ emb[idx]
    dense_scores[idx] = -np.inf
    dense_rank = [p for p in _topk_positions(dense_scores, n_retrieve) if p != idx]

    # C. Quota-based candidate generation -> top-N candidates for the cross-encoder.
    # Uses configurable RRF, Dense-only, and BM25-only quotas from config.py.
    cands = select_quota_candidates(
        bm25_rank,
        dense_rank,
        n_cand=n_cand,
        k_rrf=config.RRF_K,
        fusion_weights=config.V2_FUSION_WEIGHTS,
        rrf_quota=config.CANDIDATE_RRF_QUOTA,
        dense_quota=config.CANDIDATE_DENSE_QUOTA,
        bm25_quota=config.CANDIDATE_BM25_QUOTA,
        strong_dense_cutoff=config.CANDIDATE_STRONG_DENSE_CUTOFF,
        strong_bm25_cutoff=config.CANDIDATE_STRONG_BM25_CUTOFF,
    )
    from src.duplicates import distinct_candidates
    cands = list(distinct_candidates(row, cands, records.__getitem__))
    if not cands:
        return None
    return {
        "idx": idx, "row": row, "bm25_query": bm25_query,
        "bm25_scores": bm25_scores, "self_bm25": self_bm25, "bm25_rank": bm25_rank,
        "dense_scores": dense_scores, "dense_rank": dense_rank, "cands": cands,
    }


def _finalize_article(prepared, rerank_scores, records, bm25, emb, max_views, max_date,
                      current_ver, include_candidate_cache=False):
    """Steps D-H for ONE prepared article: rank, evidence, optional cache rows."""
    row = prepared["row"]
    cands = prepared["cands"]
    bm25_scores = prepared["bm25_scores"]
    dense_scores = prepared["dense_scores"]
    bm25_rank = prepared["bm25_rank"]
    dense_rank = prepared["dense_rank"]
    self_bm25 = prepared["self_bm25"]
    bm25_query = prepared["bm25_query"]
    rerank_scores = np.asarray(rerank_scores, dtype=np.float32)

    recs = _rank_and_build(
        row, cands, rerank_scores, records, emb, bm25, bm25_scores, dense_scores,
        bm25_query,
        {c: i + 1 for i, c in enumerate(bm25_rank)},
        {c: i + 1 for i, c in enumerate(dense_rank)},
        max_views, max_date, current_ver,
        self_bm25=self_bm25,
    )
    if not include_candidate_cache:
        return recs, cands

    bm25_pos = {c: i + 1 for i, c in enumerate(bm25_rank)}
    dense_pos = {c: i + 1 for i, c in enumerate(dense_rank)}
    version = config.get_pipeline_version()
    cache_rows = [{
        "article_id": str(row["id"]),
        "pair_revision": _pair_revision(row, records[c]),
        "candidate_article_id": str(records[c]["id"]),
        "bm25_score": float(bm25_scores[c]),
        "dense_score": float(dense_scores[c]),
        "rerank_score": float(rerank_scores[i]),
        "bm25_rank": bm25_pos.get(c),
        "dense_rank": dense_pos.get(c),
        "self_bm25": self_bm25,
        "pipeline_version": version,
    } for i, c in enumerate(cands)]
    return recs, cands, cache_rows, cands


def _precompute_for_article(
    idx, records, bm25, reranker, emb, max_views, max_date, n_retrieve, n_cand,
    include_candidate_cache: bool = False, known_scores=None,
):
    """
    Compute the top recommendations for ONE article against the full corpus.

    Returns ``(recs, candidates)`` by default. When ``include_candidate_cache`` is
    true it returns ``(recs, candidates, cache_rows, dense_reverse_candidates)``.
      * recs       -> rows ready for persistence (each carries a raw rerank_score)
      * candidates -> the fused candidate positions, reused by the reverse-push
                      so we know which existing articles this one is close to.
    """
    prepared = _prepare_article(idx, records, bm25, emb, n_retrieve, n_cand)
    if prepared is None:
        return ([], [], [], []) if include_candidate_cache else ([], [])

    known_scores = known_scores or {}
    missing = [c for c in prepared["cands"] if str(records[c]["id"]) not in known_scores]
    values = dict(known_scores)
    if missing:
        scores = reranker.score_pairs(prepared["row"]["text_rerank"], [records[c]["text_rerank"] for c in missing],
                                      is_search=False, batch_size=32)
        if len(scores) != len(missing) or not np.all(np.isfinite(scores)):
            raise ValueError("Incomplete or invalid cross-encoder response")
        values.update((str(records[c]["id"]), score) for c, score in zip(missing, scores))
    rerank_scores = np.asarray([values[str(records[c]["id"])] for c in prepared["cands"]], dtype=np.float32)
    return _finalize_article(
        prepared, rerank_scores, records, bm25, emb, max_views, max_date,
        config.get_pipeline_version(), include_candidate_cache=include_candidate_cache,
    )


def _reverse_push_cached(
    db, new_positions, candidate_map, records, emb, bm25, reranker,
    max_views, max_date, new_id_set, id_to_pos, progress_cb=None, stats=None,
):
    """Incrementally update old lists from their persisted reranked shortlists.

    Reuse version-compatible neural pair scores and refresh keyword scores only
    for the bounded pool. Historical retrieval ranks are not current corpus ranks
    and are deliberately omitted from agreement scoring. Missing caches seed from
    published results; a forward rebuild is needed to restore a full shortlist.

    Rerank calls are batched across a bounded group of old source articles: all
    missing pairs are collected first, sent in as few HTTP requests as the pair
    cap allows, then each article is finalized with its own scores.  Ranking for
    each article is unchanged.  ``stats`` (optional dict) receives measured HTTP
    request/pair counters.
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
    http_requests = http_pairs_sent = 0
    group_size = max(1, int(getattr(config, "PRECOMPUTE_GROUP_ARTICLES", 16)))
    http_pairs = max(1, int(getattr(config, "PRECOMPUTE_HTTP_PAIRS", 1024)))
    microbatch = max(1, int(getattr(config, "PRECOMPUTE_GPU_MICROBATCH", 128)))

    positions = list(reverse)
    done = 0
    for group_start in range(0, total, group_size):
        group = positions[group_start:group_start + group_size]
        priors = {}
        if db is not None:
            for i in range(0, len(group), 32):
                chunk = group[i:i + 32]
                priors.update(ArticleRepository.candidate_cache_batch(
                    db, [str(records[p]['id']) for p in chunk]))

        work = []
        pending = []  # (work_index, slot, source_text, target_text)
        for opos in group:
            done += 1
            if progress_cb and (done % report_every == 0 or done == total):
                progress_cb(done, total, str(records[opos].get("title", "")))

            new_neighbors = reverse[opos]
            old_id = str(records[opos]["id"])
            cached = priors.get(old_id, []) if db is not None else ArticleRepository.get_candidate_cache(db, old_id)
            cached = [row for row in cached if row.get("pipeline_version") == current_ver]
            if db is not None:
                checked = []
                for item in cached:
                    pos = id_to_pos.get(str(item["candidate_article_id"]))
                    if pos is not None:
                        valid = item.get("pair_revision") == _pair_revision(records[opos], records[pos])
                        checked.append(dict(item) if valid else dict(item, rerank_score=None))
                cached = checked
            if db is not None and len(records) - 1 <= config.N_CANDIDATES:
                known = {str(r["candidate_article_id"]): r["rerank_score"] for r in cached
                         if r["rerank_score"] is not None}
                prepared = _prepare_article(opos, records, bm25, emb, len(records) - 1, len(records) - 1)
                item = {"kind": "rebuild", "opos": opos, "old_id": old_id,
                        "prepared": prepared, "known": known, "slots": []}
                if prepared is not None:
                    for k, c in enumerate(prepared["cands"]):
                        if str(records[c]["id"]) in known:
                            continue
                        item["slots"].append(k)
                        pending.append((len(work), k, prepared["row"]["text_rerank"],
                                        records[c]["text_rerank"]))
                work.append(item)
                continue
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
                        "rerank_score": None, "bm25_rank": None,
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
            item = {"kind": "normal", "opos": opos, "old_id": old_id,
                    "cand_positions": cand_positions, "rerank_scores": rerank_scores,
                    "bm25_values": bm25_values, "dense_values": dense_values,
                    "bm25_query": bm25_query, "self_bm25": self_bm25,
                    "bm25_ranks": bm25_ranks, "dense_ranks": dense_ranks,
                    "missing": missing}
            for slot in missing:
                pending.append((len(work), slot, records[opos]["text_rerank"],
                                records[cand_positions[slot]]["text_rerank"]))
            work.append(item)

        # One bounded HTTP batch covers the whole group's missing pairs.
        score_map = {}
        for chunk_start in range(0, len(pending), http_pairs):
            chunk = pending[chunk_start:chunk_start + http_pairs]
            scores = reranker.score_pair_batch(
                [(a, b) for (_wi, _slot, a, b) in chunk], batch_size=microbatch)
            if len(scores) != len(chunk) or not np.all(np.isfinite(scores)):
                raise ValueError("Incomplete or invalid cross-encoder response")
            http_requests += 1
            http_pairs_sent += len(chunk)
            for (wi, slot, _a, _b), score in zip(chunk, scores):
                score_map[(wi, slot)] = float(score)

        for wi, item in enumerate(work):
            opos, old_id = item["opos"], item["old_id"]
            if item["kind"] == "rebuild":
                prepared, known = item["prepared"], item["known"]
                if prepared is None:
                    ArticleRepository.save_recommendations(db, old_id, [], commit=False)
                    ArticleRepository.replace_candidate_cache(db, old_id, [])
                    refreshed.append({"id": old_id, "title": str(records[opos].get("title", ""))})
                    continue
                values = dict(known)
                for k in item["slots"]:
                    values[str(records[prepared["cands"][k]]["id"])] = score_map[(wi, k)]
                rerank_scores = np.asarray(
                    [values[str(records[c]["id"])] for c in prepared["cands"]], dtype=np.float32)
                recs, _, rows, _ = _finalize_article(
                    prepared, rerank_scores, records, bm25, emb, max_views, max_date,
                    current_ver, include_candidate_cache=True)
                hits = sum(str(r["candidate_article_id"]) in known for r in rows)
                reused_pairs += hits
                scored_pairs += len(rows) - hits
                ArticleRepository.save_recommendations(db, old_id, recs, commit=False)
                ArticleRepository.replace_candidate_cache(db, old_id, rows)
                refreshed.append({"id": old_id, "title": str(records[opos].get("title", ""))})
                continue

            rerank_scores = item["rerank_scores"]
            missing = item["missing"]
            for slot in missing:
                rerank_scores[slot] = score_map[(wi, slot)]
            scored_pairs += len(missing)
            reused_pairs += len(item["cand_positions"]) - len(missing)
            cand_positions = item["cand_positions"]
            if not cand_positions:
                continue

            # Shared scoring only indexes candidate positions. Sparse mappings avoid
            # allocating and zeroing two corpus-sized arrays for every old source.
            bm25_values, dense_values = item["bm25_values"], item["dense_values"]
            bm25_all, dense_all = {}, {}
            for i, pos in enumerate(cand_positions):
                bm25_all[pos] = bm25_values[i]
                dense_all[pos] = dense_values[i]
            rerank_vec = np.asarray(rerank_scores, dtype=np.float32)
            recs = _rank_and_build(
                records[opos], cand_positions, rerank_vec, records, emb, bm25,
                bm25_all, dense_all, item["bm25_query"], item["bm25_ranks"], item["dense_ranks"],
                max_views, max_date, current_ver, self_bm25=item["self_bm25"],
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
                "pair_revision": _pair_revision(records[opos], records[cand_positions[i]]),
                "bm25_score": float(bm25_values[i]),
                "dense_score": float(dense_values[i]),
                "rerank_score": float(rerank_vec[i]),
                "bm25_rank": item["bm25_ranks"].get(cand_positions[i]),
                "dense_rank": item["dense_ranks"].get(cand_positions[i]),
                "self_bm25": item["self_bm25"],
                "pipeline_version": current_ver,
            } for i in keep]
            ArticleRepository.replace_candidate_cache(db, old_id, cache_rows)
            refreshed.append({"id": old_id, "title": str(records[opos].get("title", ""))})
    if stats is not None:
        stats["reverse_http_requests"] = http_requests
        stats["reverse_http_pairs"] = http_pairs_sent
        stats["reverse_avg_pairs_per_request"] = (
            round(http_pairs_sent / http_requests, 2) if http_requests else 0.0)
    return refreshed, reused_pairs, scored_pairs


# ─── Monitoring helper ───────────────────────────────────────────────────────

def _record_worker_timing(stage_ms: dict, reranker, prefix: str = "rerank_",
                          fetch_worker_stats: bool = False) -> None:
    """Attach measured HTTP/worker timing (and optional GPU stats) to stage_ms.

    Values come from the remote client's own counters; nothing is estimated.
    The GPU snapshot is fetched from the worker's authenticated /stats endpoint
    at most once per job and never fails the pipeline.
    """
    try:
        model = getattr(reranker, "model", None)
        timing_fn = getattr(model, "timing", None)
        if callable(timing_fn):
            for key, value in timing_fn().items():
                stage_ms[f"{prefix}{key}"] = value
        if fetch_worker_stats:
            fetch = getattr(model, "fetch_stats", None)
            stats = fetch() if callable(fetch) else {}
            if stats:
                gpus = stats.get("gpus") or []
                for i, gpu in enumerate(gpus[:2]):
                    stage_ms[f"gpu{i}_util_avg_pct"] = gpu.get("util_avg_pct")
                    stage_ms[f"gpu{i}_util_max_pct"] = gpu.get("util_max_pct")
                    stage_ms[f"gpu{i}_vram_peak_mb"] = gpu.get("vram_peak_mb")
                stage_ms["worker_fp16"] = stats.get("fp16")
                stage_ms["worker_oom_events"] = stats.get("oom_events")
                stage_ms["worker_queue_max_ms"] = stats.get("queue_max_ms")
                stage_ms["worker_inference_ms"] = stats.get("inference_ms")
    except Exception as exc:  # noqa: BLE001 - diagnostics must never fail a job
        stage_ms[f"{prefix}worker_stats_error"] = type(exc).__name__


def _finish_monitoring(
    db, record_id: str, resource_monitor, status: str,
    t_job_start: float, articles_success: int, articles_failed: int,
    stage_ms: dict, error_message: str = None,
) -> None:
    """Write final monitoring record. Silently swallows errors to never break the pipeline."""
    if not _MONITORING_OK or not record_id:
        return
    try:
        if resource_monitor:
            resource_monitor.stop()
            rs = resource_monitor.get_summary()
        else:
            rs = {}
        duration_ms = (time.time() - t_job_start) * 1000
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
        )
    except Exception as e:
        db.rollback()
        print(f"[Monitoring] Could not close record: {e}")


# ─── Main pipeline ───────────────────────────────────────────────────────────

from src import compute_control


@compute_control.managed("precompute")
def run_ingestion_pipeline(
    csv_source: Union[str, Path, io.BytesIO],
    job_id: str,
    limit: Optional[int] = None,
    recompute_all_recommendations: bool = False,
    dataset_id: str = "default",
    embedding_batch_size: int = 128,
):
    """
    CSV -> clean -> PostgreSQL -> embeddings -> full-corpus BM25+dense -> RRF -> rerank
        -> boosts -> MMR -> top-10 saved.

    Recommendation maintenance is INCREMENTAL by default:
      * the uploaded (new) articles are precomputed against the WHOLE database, and
      * existing articles that a new article is close to get a reverse-push update.

    Pass ``recompute_all_recommendations=True`` to rebuild every article's list
    from scratch (correct but slower — the "Option A" full rebuild).
    """
    control = db = SessionLocal()
    data_connection = None
    from .dataset_repository import DatasetRepository

    t_job = time.time()
    _stage_ms = {"rerank_ms": 0.0, "reverse_ms": 0.0, "reverse_articles": 0}
    exec_record_id = None
    resource_monitor = None
    n = 0
    failed = 0

    try:
        # Startup and dataset creation own schema DDL. Running migrations on a
        # second connection here can wait on locks held by this very session.
        schema_name = resolve_schema(db, dataset_id)
        set_search_path(db, schema_name)
        DatasetRepository.precompute_strategy(db, dataset_id)
        reverse_strategy = "cached"
        _stage_ms.update(reverse_strategy="cached", cached_maintenance_version=2)
        def upd(**kw):
            if data_connection is not None and kw.get("status") == "completed":
                # Serialize publication with the cancel endpoint. Both lock the job row.
                compute_control.boundary(job_id)
                job_cancel.check(db, job_id, lock=True)
                ArticleRepository.update_job(db, job_id, **kw)
                data_connection.commit()
                if not config.KAGGLE_CHILD:
                    from api.server import invalidate_dataset_runtime
                    invalidate_dataset_runtime(dataset_id)
            else:
                if data_connection is not None:
                    job_cancel.check(control, job_id)
                ArticleRepository.update_job(control, job_id, **kw)
        current_version = config.get_pipeline_version()
        upd(pipeline_version=current_version)

        # ── Open monitoring record ────────────────────────────────────────────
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
                    metadata={
                        "dataset_id": dataset_id,
                        "schema_name": schema_name,
                        "recompute_all": recompute_all_recommendations,
                        "limit": limit,
                        "reverse_strategy": reverse_strategy,
                    },
                )
                exec_record_id = exec_rec.id
                print(f"[Monitoring] Record opened: {exec_record_id}")
            except Exception as mon_err:
                db.rollback()
                if resource_monitor:
                    resource_monitor.stop()
                print(f"[Monitoring] Could not open record: {mon_err}")

        # Repository commits flush this session but cannot publish the outer
        # transaction. Progress remains visible through the control session.
        data_connection = control.get_bind().connect()
        data_connection.begin()
        db = Session(bind=data_connection, join_transaction_mode="rollback_only")
        set_search_path(db, schema_name)

        # Compare with previous completed ingestion job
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
                print(
                    f"[Pipeline] Notice: Stored recommendation configuration differs from {current_version}. "
                    f"Forcing full recommendation recompute to maintain score scale integrity."
                )
                recompute_all_recommendations = True

        # 1. Parse CSV
        upd(status="processing", message="STAGE:PARSE|Parsing and validating CSV records...")
        _t0 = time.time()
        raw_df = pd.read_csv(csv_source)
        if limit and limit > 0:
            raw_df = raw_df.head(limit)
        _stage_ms["parse_ms"] = round((time.time() - _t0) * 1000, 1)
        upd(
            total_articles=len(raw_df),
            message=f"STAGE:CLEAN|Cleaning and normalizing {len(raw_df)} articles...",
        )

        # 2. Clean records
        _t0 = time.time()
        df = clean_dataframe(raw_df)
        _stage_ms["clean_ms"] = round((time.time() - _t0) * 1000, 1)
        n = len(df)
        if n == 0:
            raise ValueError("CSV contained no usable articles.")

        records = df.to_dict("records")
        ids = [str(r["id"]) for r in records]

        # Check existing state in PostgreSQL for validation and skip-unchanged optimization
        existing_rows = db.query(Article.id, Article.text_embed, Article.embedding.isnot(None), Article.text_rerank).filter(
            Article.id.in_(ids)
        ).all()
        existing_map = {r[0]: (r[1], r[2], r[3]) for r in existing_rows}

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
            aid for aid, (_, has_vector, _) in existing_map.items() if not has_vector
        }
        changed_ids.update(r["id"] for r in records if r["id"] in existing_map
                           and existing_map[r["id"]][2] != r["text_rerank"])
        ArticleRepository.invalidate_candidate_pairs(db, list(changed_ids))

        dup_count = len(raw_df) - len(df)
        val_summary = (
            f"{len(raw_df)} parsed -> {len(df)} unique articles "
            f"({dup_count} dupes dropped, {len(new_ids)} new, {len(changed_ids)} modified, "
            f"{len(existing_map) - len(changed_ids)} unchanged)"
        )
        print(f"[Pipeline] Validation: {val_summary}")
        upd(total_articles=n, message=f"STAGE:STORAGE|Validation: {val_summary}. Saving to DB...")

        # 3. Persist articles with batched INSERT ... ON CONFLICT
        _t0 = time.time()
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
        _stage_ms["storage_ms"] = round((time.time() - _t0) * 1000, 1)

        # 4. Build and persist embeddings (only for new, modified, or missing-vector articles)
        _t0 = time.time()
        if needs_emb_ids:
            upd(message=f"STAGE:EMBEDDING|Embedding {len(needs_emb_ids)} articles (skipping {len(ids) - len(needs_emb_ids)} unchanged)...")
            embedder = get_embedder(role="precompute")
            emb_records = [r for r in records if r["id"] in needs_emb_ids]
            emb_ids = [r["id"] for r in emb_records]
            emb_texts = [r["text_embed"] for r in emb_records]

            chunk_size, t0 = embedding_batch_size, time.time()
            for i in range(0, len(emb_texts), chunk_size):
                if data_connection is not None:
                    job_cancel.check(control, job_id)
                chunk_vectors = job_cancel.model_call(job_id, embedder, embedder.encode,
                    emb_texts[i:i + chunk_size],
                    batch_size=32,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                ArticleRepository.bulk_set_embeddings(db, emb_ids[i:i + chunk_size], chunk_vectors)
                done_emb = min(i + chunk_size, len(emb_texts))
                eta = (time.time() - t0) / done_emb * (len(emb_texts) - done_emb)
                upd(
                    processed_articles=int(0.40 * done_emb),
                    message=f"STAGE:EMBEDDING|Embedded {done_emb}/{len(emb_texts)} articles (ETA {_fmt_eta(eta)})...",
                )
        else:
            print(f"[Pipeline] All {len(ids)} articles have up-to-date embeddings. Skipping embedding stage.")
            upd(message="STAGE:EMBEDDING|All embeddings up-to-date. Skipped embedding step.")

        _stage_ms["embedding_ms"] = round((time.time() - _t0) * 1000, 1)
        _stage_ms["embedding_articles"] = len(needs_emb_ids)
        if needs_emb_ids and _stage_ms["embedding_ms"] > 0:
            _stage_ms["embed_ms_per_article"] = round(
                _stage_ms["embedding_ms"] / max(len(needs_emb_ids), 1), 2
            )

        needs_recs_ids = needs_emb_ids | changed_ids | (set(ids) - has_current_recs_set)
        # Early exit if everything is already precomputed (perfectly idempotent re-upload)
        if not recompute_all_recommendations and not needs_recs_ids:
            if exec_record_id:
                _finish_monitoring(control, exec_record_id, resource_monitor, "completed",
                                   t_job, n, 0, _stage_ms)
            upd(
                status="completed",
                processed_articles=n,
                refreshed_articles=0,
                message=f"STAGE:COMPLETE|All {n} articles and recommendations already up-to-date ({val_summary}).",
            )
            print(f"[Pipeline] Idempotent upload: no articles needed embedding or recommendation recalculation.")
            return job_id

        # 5. Build a FULL-corpus index (already-stored articles + the new ones).
        upd(message="STAGE:INDEX|Building full-corpus BM25 index...")
        _t0 = time.time()
        full_records, full_emb, id_to_pos = _load_full_corpus(db)
        n_total = len(full_records)
        if n_total == 1:
            print("[Pipeline] Only one article in the corpus; no neighbours to precompute.")
        bm25 = BM25Index(full_records)
        _stage_ms["index_ms"] = round((time.time() - _t0) * 1000, 1)
        _stage_ms["corpus_size"] = n_total

        # 6. Determine articles needing recommendations
        new_id_set = set(ids)
        if recompute_all_recommendations:
            target_positions = list(range(n_total))                       # Option A: full rebuild
        else:
            # Only articles that are brand new, had text changes, or don't have valid current recommendations
            target_positions = [id_to_pos[i] for i in needs_recs_ids if i in id_to_pos]

        # Positions of genuinely new or changed articles that need to reverse-push into older articles
        new_or_changed_positions = [id_to_pos[i] for i in (new_ids | changed_ids) if i in id_to_pos]

        # 6a. Rerank candidates and save recommendations in batches
        upd(message="STAGE:RERANK|Loading cross-encoder (first run downloads ~1 GB, can take minutes)...")
        reranker = Reranker()
        if data_connection is not None:
            reranker.score_pairs = job_cancel.tracked_scorer(job_id, reranker, control)
            # The batched path is the one the forward/reverse loops use; track it
            # too so device reporting and cancellation behave identically.
            if hasattr(reranker, "score_pair_batch"):
                reranker.score_pair_batch = job_cancel.tracked_scorer(
                    job_id, reranker, control, method="score_pair_batch")

        max_views = int(max((r["page_views"] for r in full_records), default=0)) or 1
        max_date = max((r["date"] for r in full_records if pd.notna(r["date"])), default=None)
        n_retrieve = min(config.N_RETRIEVE, max(n_total - 1, 0))
        n_cand = min(config.N_CANDIDATES, max(n_total - 1, 0))

        candidate_map: Dict[int, List[int]] = {}
        # Distinct EXISTING articles that any new article is close to. This grows as
        # the precompute loop runs, which lets us estimate the reverse-update
        # workload (and therefore an honest, whole-job time-left) BEFORE that pass.
        reverse_seen: set = set()
        track_reverse = (not recompute_all_recommendations) and config.INCREMENTAL_RECOMMENDATIONS
        forward_pairs = 0
        forward_http_requests = 0
        failed, t0 = 0, time.time()
        total_targets = max(len(target_positions), 1)

        # Cross-article batching: prepare a bounded group of source articles,
        # then rerank ALL their missing pairs in as few HTTP requests as the
        # configured pair cap allows.  Ranking itself is unchanged - each
        # article is finalized with exactly the scores its own call would get.
        group_size = max(1, int(getattr(config, "PRECOMPUTE_GROUP_ARTICLES", 16)))
        http_pairs = max(1, int(getattr(config, "PRECOMPUTE_HTTP_PAIRS", 1024)))
        microbatch = max(1, int(getattr(config, "PRECOMPUTE_GPU_MICROBATCH", 128)))
        done = 0

        next_poll = 0.0
        for group_start in range(0, len(target_positions), group_size):
            group = target_positions[group_start:group_start + group_size]
            prepared_list = []
            pending = []  # (prepared_index, candidate_index, source_text, target_text)
            for pos in group:
                # Keep responsive cancellation without one network round trip per article.
                if data_connection is not None and time.monotonic() >= next_poll:
                    job_cancel.check(control, job_id)
                    next_poll = time.monotonic() + 0.5
                prepared = _prepare_article(pos, full_records, bm25, full_emb, n_retrieve, n_cand)
                prepared_list.append(prepared)
                if prepared is not None:
                    for k, c in enumerate(prepared["cands"]):
                        pending.append((len(prepared_list) - 1, k,
                                        prepared["row"]["text_rerank"],
                                        full_records[c]["text_rerank"]))

            score_map: Dict[tuple, float] = {}
            for chunk_start in range(0, len(pending), http_pairs):
                if data_connection is not None:
                    job_cancel.check(control, job_id)
                chunk = pending[chunk_start:chunk_start + http_pairs]
                scores = reranker.score_pair_batch(
                    [(a, b) for (_pi, _k, a, b) in chunk], batch_size=microbatch)
                if len(scores) != len(chunk) or not np.all(np.isfinite(scores)):
                    raise ValueError("Incomplete or invalid cross-encoder response")
                forward_http_requests += 1
                for (pi, k, _a, _b), score in zip(chunk, scores):
                    score_map[(pi, k)] = float(score)

            for pi, prepared in enumerate(prepared_list):
                done += 1
                if prepared is None:
                    recs, cands, cache_rows, reverse_candidates = [], [], [], []
                else:
                    rerank_scores = np.asarray(
                        [score_map[(pi, k)] for k in range(len(prepared["cands"]))],
                        dtype=np.float32)
                    recs, cands, cache_rows, reverse_candidates = _finalize_article(
                        prepared, rerank_scores, full_records, bm25, full_emb,
                        max_views, max_date, config.get_pipeline_version(),
                        include_candidate_cache=True)

                forward_pairs += len(cands)
                if recs or not cands:
                    ArticleRepository.save_recommendations(
                        db, str(full_records[target_positions[done - 1]]["id"]), recs, commit=False
                    )
                ArticleRepository.replace_candidate_cache(
                    db, str(full_records[target_positions[done - 1]]["id"]), cache_rows
                )
                candidate_map[target_positions[done - 1]] = reverse_candidates
                if track_reverse:
                    for cpos in reverse_candidates:
                        if str(full_records[cpos]["id"]) not in new_id_set:
                            reverse_seen.add(cpos)

                if done % config.PRECOMPUTE_COMMIT_EVERY == 0 or done == total_targets:
                    per = (time.time() - t0) / done
                    eta = per * (total_targets - done)

                    # Estimate the upcoming reverse pass so the displayed ETA covers the
                    # WHOLE job, not just this loop. Extrapolate the distinct old articles
                    # seen so far across the full upload.
                    est_rev = len(reverse_seen)
                    if track_reverse:
                        if done < total_targets:
                            est_rev = int(round(est_rev * total_targets / done))
                        eta += per * est_rev
                    eta_txt = f"ETA {_fmt_eta(eta)}"
                    if track_reverse and est_rev:
                        eta_txt += f" (incl. ~{_fmt_eta(per * est_rev)} reverse)"

                    # update_job commits and therefore commits pending recommendation writes too.
                    # Reserve the last 5% of the bar for the reverse-update pass (step 6b).
                    upd(
                        processed_articles=int(0.40 * n + 0.55 * n * done / total_targets),
                        message=(
                            f"STAGE:RERANK|Precomputed {done}/{total_targets} "
                            f"({per:.1f}s/article, {eta_txt})"
                        ),
                    )
        db.commit()
        _stage_ms["rerank_ms"] = round((time.time() - t0) * 1000, 1)
        _stage_ms["rerank_articles"] = total_targets
        _stage_ms["algorithm"] = config.ENGINE_PROFILE
        _stage_ms["shortlist_limit"] = n_cand
        _stage_ms["forward_pairs"] = forward_pairs
        _stage_ms["forward_http_requests"] = forward_http_requests
        _stage_ms["forward_avg_pairs_per_request"] = (
            round(forward_pairs / forward_http_requests, 2) if forward_http_requests else 0.0)
        if _stage_ms["rerank_ms"] > 0:
            _stage_ms["forward_pairs_per_second"] = round(1000 * forward_pairs / _stage_ms["rerank_ms"], 2)
        _stage_ms["rerank_failed"] = failed
        if total_targets > 0 and _stage_ms["rerank_ms"] > 0:
            _stage_ms["rerank_ms_per_article"] = round(
                _stage_ms["rerank_ms"] / max(total_targets, 1), 2
            )
        _record_worker_timing(_stage_ms, reranker)

        # 6b. Reverse pass: let the new articles flow into the lists of the EXISTING
        #     articles they are close to (skipped during a full rebuild).
        refreshed_infos: List[Dict[str, Any]] = []
        if track_reverse and new_or_changed_positions:
            rev_total = len(reverse_seen)
            upd(message=(
                f"STAGE:REVERSE|Re-scoring {rev_total} existing article(s) "
                f"affected by this upload..."
            ))

            t_rev = time.perf_counter()

            def _rev_progress(done_rev, total_rev, title):
                snippet = (title[:48] + "\u2026") if len(title) > 48 else title
                per_rev = (time.perf_counter() - t_rev) / max(done_rev, 1)
                eta_rev = per_rev * (total_rev - done_rev)
                # Walk the bar through its reserved final 5% (95% -> 100%) and show
                # a live time-left for this, the last, step of the job.
                upd(
                    processed_articles=int(0.95 * n + 0.05 * n * done_rev / max(total_rev, 1)),
                    message=(
                        f"STAGE:REVERSE|Re-scoring existing articles ({done_rev}/{total_rev}, "
                        f"ETA {_fmt_eta(eta_rev)}) \u2014 checking \u201c{snippet}\u201d..."
                    ),
                )

            refreshed_infos, reused_pairs, scored_pairs = _reverse_push_cached(
                db, new_or_changed_positions, candidate_map, full_records, full_emb, bm25,
                reranker, max_views, max_date, new_id_set, id_to_pos,
                progress_cb=_rev_progress, stats=_stage_ms,
            )
            _stage_ms["reverse_reused_pairs"] = reused_pairs
            _stage_ms["reverse_scored_pairs"] = scored_pairs
            # A cancel requested while reverse writes were queued must be seen
            # before publication, so the whole job still rolls back atomically.
            if data_connection is not None:
                job_cancel.check(control, job_id)
            db.commit()
            _stage_ms["reverse_ms"] = round((time.perf_counter() - t_rev) * 1000, 1)
            _stage_ms["reverse_articles"] = len(refreshed_infos)
            _stage_ms["reverse_strategy"] = reverse_strategy
            _record_worker_timing(_stage_ms, reranker, prefix="job_", fetch_worker_stats=True)

            count = len(refreshed_infos)
            upd(refreshed_articles=count)
            if refreshed_infos:
                upd(message=(
                    f"STAGE:REVERSE|Updated precomputed recommendations for {count} "
                    f"existing article(s): {_titles_summary(refreshed_infos)}"
                ))
            else:
                upd(message="STAGE:REVERSE|No existing articles needed refreshing for this upload.")
            print(f"[Pipeline] Reverse pass refreshed {count} existing article(s).")

        note = f" ({failed} skipped)" if failed else ""
        extra_msg = ""
        if refreshed_infos:
            extra_msg = (f" Reverse-updated {len(refreshed_infos)} existing article(s): "
                         f"{_titles_summary(refreshed_infos)}.")
        if exec_record_id:
            _finish_monitoring(control, exec_record_id, resource_monitor, "completed",
                               t_job, n - failed, failed, _stage_ms)
        upd(
            status="completed",
            processed_articles=n,
            refreshed_articles=len(refreshed_infos),
            message=(f"STAGE:COMPLETE|Processed {n} articles{note} in {_fmt_eta(time.time() - t_job)} "
                     f"using cached reverse maintenance.{extra_msg}"),
        )

    except Exception as exc:
        if not isinstance(exc, InterruptedError):
            print(f"[Pipeline Error] {traceback.format_exc()}")
        try:
            if data_connection is not None:
                data_connection.rollback()
            control.rollback()  # ensure the failure status can be written after a DB error
            ArticleRepository.update_job(
                control,
                job_id,
                status="cancelled" if isinstance(exc, InterruptedError) else "failed",
                message="Upload cancelled and rolled back." if isinstance(exc, InterruptedError) else "Processing encountered an error",
                error=str(exc)[:2000],
            )
        except Exception as inner:
            print(f"[Pipeline] Could not record failure: {inner}")
        # ── Close monitoring record (failure) ─────────────────────────────────
        if exec_record_id:
            try:
                _finish_monitoring(control, exec_record_id, resource_monitor,
                                   "cancelled" if isinstance(exc, InterruptedError) else "failed",
                                   t_job, max(n - failed, 0), failed, _stage_ms,
                                   error_message=str(exc)[:2000])
            except Exception:
                pass
    finally:
        db.close()
        if data_connection is not None:
            data_connection.close()
            control.close()
        reset_search_path()
