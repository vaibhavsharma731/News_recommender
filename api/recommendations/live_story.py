"""Article-to-article retrieval, qualification, ranking and result evidence for the live pipeline."""

import json
import time
from datetime import datetime, timezone

import numpy as np

import config
from api.recommendations.contracts import RecommendRequest, live_feature_settings
from api.recommendations.enrichment import apply_live_enrichment
from db.repository import ArticleRepository, LIVE_PUBLICATION_ZONE
from src.calibration import ConfidenceCalibrator
from src.duplicates import distinct_candidates
from src.scoring import boost_parts, mmr
from src.story_signals import classify_story_match


def _eligible_candidates(candidates, source, source_id, source_terms, as_of, lexical_only, top_k):
    """Qualify story matches, using broader coverage only to fill available slots."""
    eligible = []
    broader = []
    eligibility_rejections: dict[str, int] = {}
    for cand in candidates:
        if str(cand["id"]) == source_id:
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

    shortage = max(0, top_k - len(eligible))
    if shortage:
        broader.sort(key=lambda c: (-c["dense_score"], -c["rrf_score"], c["id"]))
        eligible.extend(broader[:shortage])
    return eligible, eligibility_rejections


def _score_candidates(eligible, source, source_views, as_of, lexical_only, use_boosts, mark_stage):
    """Set baseline relevance and editorial boosts, and return their normalization bounds."""
    max_views = max([source_views or 0] + [c.get("page_views") or 0 for c in eligible])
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
    if use_boosts and eligible:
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

    return max_views, max_date


def compute_live_article_recommendations(db, body: RecommendRequest, source_art, started, *, database_cache) -> dict:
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
    candidates = list(distinct_candidates(source, candidates, lambda row: row))
    mark_stage("candidate_merge_and_load")
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
    as_of = body.as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)

    source_terms = set(source["story_terms_list"])
    eligible, eligibility_rejections = _eligible_candidates(
        candidates, source, str(source_art.id), source_terms, as_of, lexical_only, body.top_k
    )
    mark_stage("eligibility")
    max_views, max_date = _score_candidates(
        eligible, source, source_art.page_views, as_of, lexical_only, body.use_boosts, mark_stage
    )

    def presentation_order(i):
        cand = eligible[i]
        return cand["qualification"]["class"] == "broader_topic", -cand["final_score"], cand["id"]

    # Keep the baseline for evidence before applying optional adjustments.
    baseline_order = sorted(range(len(eligible)), key=presentation_order)
    baseline_rank = {int(i): r + 1 for r, i in enumerate(baseline_order)}
    baseline_scores = {str(c["id"]): round(float(c["final_score"]), 6) for c in eligible}

    feature_settings = live_feature_settings(body)
    entity_runtime, l2_runtime, entity_ms, l2_ms = apply_live_enrichment(
        db, source, str(source_art.id), eligible, feature_settings, mark_stage
    )

    if entity_runtime["adjustments"] or l2_runtime["mode"] == "active":
        raw_order = sorted(baseline_order, key=presentation_order)
        raw_rank = {i: rank + 1 for rank, i in enumerate(raw_order)}
    else:
        raw_order, raw_rank = baseline_order, baseline_rank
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
            "database_cache": database_cache,
        },
        "entity_diagnostics": entity_diagnostics,
        "l2_diagnostics": l2_diagnostics,
        "recommendations": recs,
        **({"fallback": fallback} if fallback else {}),
    }
