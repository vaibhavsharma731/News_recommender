"""Optional entity and experimental relationship adjustments for eligible live stories."""

import time

import numpy as np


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
    need_entities = feature_settings["entity_requested"] or feature_settings["l2_requested"]
    if need_entities and eligible:
        t_entity = time.perf_counter()
        try:
            from db.entities import bulk_get_entities
            entity_map = bulk_get_entities(
                db, [source_id] + [str(c["id"]) for c in eligible])
            source_entities = entity_map.get(source_id, [])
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

    return entity_runtime, l2_runtime, entity_ms, l2_ms
