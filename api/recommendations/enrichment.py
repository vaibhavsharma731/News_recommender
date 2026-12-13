"""Score eligible Live stories with stored entities and an optional experimental ranker."""

import time

import numpy as np
from sqlalchemy.exc import DBAPIError


def apply_live_enrichment(db, source, source_id, eligible, feature_settings, mark_stage):
    """Adjust candidate scores in place and report coverage, ranker state and timings."""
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
    adjust = feature_settings["entity_requested"] and feature_settings["entity_strength"] > 0
    if feature_settings["entity_requested"] and not adjust:
        entity_runtime["status"] = "zero_strength"
    elif adjust and not eligible:
        entity_runtime["status"] = "no_candidates"
    need_entities = adjust or feature_settings["l2_requested"]
    if need_entities and eligible:
        t_entity = time.perf_counter()
        try:
            from db.entities import bulk_get_entities
            with db.begin_nested():
                entity_map = bulk_get_entities(
                    db, [source_id] + [str(c["id"]) for c in eligible], current_only=True)
            source_entities = entity_map.get(source_id, [])
        except DBAPIError as exc:
            if exc.connection_invalidated:
                raise
            for runtime in (entity_runtime, l2_runtime):
                if runtime["status"] == "pending":
                    runtime.update(status="unavailable",
                                   reason=f"Entity storage unavailable ({type(exc).__name__})")
        entity_ms += (time.perf_counter() - t_entity) * 1000
        if entity_map:
            covered = sum(1 for c in eligible if entity_map.get(str(c["id"])))
            entity_runtime["source_entity_count"] = len(source_entities)
            entity_runtime["candidate_coverage"] = round(covered / max(1, len(eligible)), 4)

    if adjust and eligible:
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
                entity_runtime["reason"] = "No current entities for this source. Scores are unchanged."
            elif applied:
                entity_runtime["status"] = "active"
                entity_runtime["enabled"] = True
            else:
                entity_runtime["status"] = "no_overlap"
                entity_runtime["reason"] = "No qualifying entity match. Scores are unchanged."
    mark_stage("entity_ranking")

    if l2_runtime["status"] == "pending":
        t_l2 = time.perf_counter()
        try:
            _run_ranker(db, source, eligible, source_entities, entity_map, l2_runtime)
        except Exception as exc:
            # Optional model failures must leave the entire baseline intact.
            if isinstance(exc, DBAPIError) and exc.connection_invalidated:
                raise
            l2_runtime.update(status="unavailable", mode="off", ready=False,
                              reason=f"Ranker failed ({type(exc).__name__}). Baseline retained.",
                              probs=None, utilities=None)
        l2_ms = (time.perf_counter() - t_l2) * 1000
    mark_stage("experimental_ranker")
    return entity_runtime, l2_runtime, entity_ms, l2_ms


def _run_ranker(db, source, eligible, source_entities, entity_map, runtime):
    from db.entities import bulk_get_entity_corpus_df
    from db.live_bm25 import load_idf_lookup
    from src.experimental_ranker import (
        CLASS_LABELS, apply_shadow, blend_scores, get_ranker, predict_proba, utility,
    )
    from src.live_features import build_feature_rows, check_feature_parity, tokens

    ranker = get_ranker()
    runtime.update(ready=bool(ranker.ready), artifact_sha256=ranker.artifact_sha256 or None,
                   reason=ranker.reason or None)
    if not ranker.ready:
        runtime["status"] = "not_ready"
        return
    if not eligible:
        runtime["status"] = "no_candidates"
        return
    if not source_entities:
        runtime.update(status="no_source_entities", reason="No current entities for this source.")
        return

    started = time.perf_counter()
    # Skip expensive corpus queries if this run used the PostgreSQL baseline.
    if any(c.get("bm25_raw") is None or c.get("self_bm25") is None for c in eligible):
        runtime.update(status="incompatible_features", reason="Complete corpus BM25 scores are required.")
        return
    words = set()
    for item in [source, *eligible]:
        words.update(tokens(f"{item.get('title') or ''}. {item.get('description') or ''}"))
    keys = {e["entity_key"] for group in entity_map.values() for e in group}
    with db.begin_nested():
        idf, corpus_n = load_idf_lookup(db, terms=words)
        df = None
        if corpus_n:
            df, _ = bulk_get_entity_corpus_df(db, sorted(keys), corpus_n=corpus_n)
    ok, reason = check_feature_parity(eligible, idf_lookup=idf, entity_df=df, corpus_n=corpus_n)
    if not ok:
        runtime.update(status="incompatible_features", reason=reason)
        return
    rows = build_feature_rows(source, eligible, source_entities, entity_map,
                              columns=ranker.columns, idf_lookup=idf, entity_df=df,
                              corpus_n=corpus_n)
    runtime["features_ms"] = round((time.perf_counter() - started) * 1000, 3)
    started = time.perf_counter()
    probs = predict_proba(rows, ranker)
    runtime["predict_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if (probs.shape != (len(eligible), len(CLASS_LABELS)) or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any()
            or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)):
        runtime.update(status="not_ready", ready=False, reason="Invalid ranker probabilities. Baseline retained.")
        return
    utilities = utility(probs)
    runtime.update(probs=probs, utilities=utilities)
    scores = np.asarray([c["final_score"] for c in eligible], dtype=np.float32)
    if runtime["shadow"]:
        runtime.update(mode="shadow", status="shadow", shadow_result=apply_shadow(scores, probs))
        return
    blended, info = blend_scores(scores, probs, runtime["influence"])
    if not info.get("applied"):
        runtime.update(mode="off", status="off", reason="No ranker influence. Baseline retained.")
        return
    updates = [
        dict(l2_utility=float(utilities[i]), l2_probabilities=[round(float(x), 6) for x in probs[i]],
             l2_applied=True, final_score=float(blended[i]))
        for i in range(len(eligible))
    ]
    for candidate, fields in zip(eligible, updates):
        candidate.update(fields)
    runtime.update(mode="active", status="active")
