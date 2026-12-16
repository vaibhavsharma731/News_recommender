"""Historical entity adjustment experiment, unused by Live recommendations."""

import time

from sqlalchemy.exc import DBAPIError


def apply_live_enrichment(db, source_id, eligible, feature_settings, mark_stage):
    """Apply the bounded entity adjustment and report coverage and elapsed time."""
    entity_runtime = {
        "requested": feature_settings["entity_requested"],
        "enabled": False,
        "status": "disabled" if not feature_settings["entity_requested"] else "pending",
        "source_entity_count": None,
        "candidate_coverage": None,
        "adjustments": 0,
        "reason": None,
    }
    entity_ms = 0.0
    adjust = feature_settings["entity_requested"] and feature_settings["entity_strength"] > 0
    if feature_settings["entity_requested"] and not adjust:
        entity_runtime["status"] = "zero_strength"
    elif adjust and not eligible:
        entity_runtime["status"] = "no_candidates"
    elif adjust:
        source_entities = []
        entity_map = {}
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
            entity_runtime.update(status="unavailable",
                                  reason=f"Entity storage unavailable ({type(exc).__name__})")
        if entity_map:
            covered = sum(1 for c in eligible if entity_map.get(str(c["id"])))
            entity_runtime["source_entity_count"] = len(source_entities)
            entity_runtime["candidate_coverage"] = round(covered / max(1, len(eligible)), 4)

        from src.live_features import entity_adjustment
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
        entity_ms = (time.perf_counter() - t_entity) * 1000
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
    return entity_runtime, entity_ms
