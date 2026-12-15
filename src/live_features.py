"""Conservative score adjustment for matching stored Live entities."""
from __future__ import annotations

from typing import Iterable, Sequence

import config

_GENERIC_ENTITY_LABELS = {"date", "acronym", "location"}


def _group_entities(entities: Iterable[dict]) -> dict:
    by_label: dict[str, set[str]] = {}
    all_keys: set[str] = set()
    for item in entities or []:
        key = str(item.get("entity_key") or "").strip()
        label = str(item.get("label") or "").strip().lower()
        if not key or not label:
            continue
        by_label.setdefault(label, set()).add(key)
        all_keys.add(key)
    return {"all": all_keys, "by_label": by_label}


def entity_adjustment(source_entities: Sequence[dict] | None,
                      candidate_entities: Sequence[dict] | None,
                      *, strength: float = 1.0,
                      max_boost: float | None = None,
                      max_penalty: float | None = None,
                      min_shared: int | None = None) -> dict:
    """Bounded multiplier plus human-readable evidence.

    ``strength == 0`` is exactly OFF (multiplier 1.0, ``applied`` False).  Missing
    entity data on either side is reported as unavailable rather than guessed.
    """
    boost_cap = max(0.0, float(config.LIVE_ENTITY_MAX_BOOST if max_boost is None else max_boost))
    penalty_cap = max(0.0, float(config.LIVE_ENTITY_MAX_PENALTY if max_penalty is None else max_penalty))
    need = int(config.LIVE_ENTITY_MIN_SHARED if min_shared is None else min_shared)
    scale = max(0.0, min(1.0, float(strength)))
    base = {
        "applied": False,
        "strength": scale,
        "multiplier": 1.0,
        "boost": 0.0,
        "penalty": 0.0,
        "shared": [],
        "shared_count": 0,
        "conflicting_labels": [],
        "reason": "disabled",
    }
    if scale <= 0.0:
        return base
    src = _group_entities(source_entities or [])
    cand = _group_entities(candidate_entities or [])
    if not src["all"] or not cand["all"]:
        base["reason"] = "entity data missing for the source or candidate"
        base["unavailable"] = True
        return base

    surf = {str(e.get("entity_key")): str(e.get("surface") or e.get("entity_key"))
            for e in list(source_entities or []) + list(candidate_entities or [])}
    shared = {}
    conflicting = []
    for label in config.GLINER_LABELS:
        if label in _GENERIC_ENTITY_LABELS:
            continue
        a, b = src["by_label"].get(label, set()), cand["by_label"].get(label, set())
        for key in a & b:
            shared.setdefault(key, label)
        if a and b and not (a & b):
            conflicting.append(label)
    matches = [{"key": k, "surface": surf.get(k, k), "label": shared[k]} for k in sorted(shared)]

    if len(shared) < max(1, need):
        # No overlap is not itself a penalty; the baseline already lacks the signal.
        base.update({
            "reason": "no matching specific entity with the same label",
            "shared": matches,
            "shared_count": len(matches),
            "conflicting_labels": conflicting,
        })
        return base

    boost = boost_cap * min(1.0, len(shared) / 3.0) * scale
    # A follow-up can name new people. Different mentions can cancel a bonus,
    # but they are insufficient evidence to demote the underlying story.
    penalty = min(boost, penalty_cap * min(1.0, len(conflicting) / 2.0) * scale)
    multiplier = round(1.0 + boost - penalty, 6)
    return {
        "applied": multiplier > 1.0,
        "strength": scale,
        "multiplier": multiplier,
        "boost": round(boost, 6),
        "penalty": round(penalty, 6),
        "shared": matches,
        "shared_count": len(matches),
        "conflicting_labels": conflicting,
        "reason": (f"{len(shared)} shared entities"
                   + (f"; conflicting {', '.join(conflicting)}" if conflicting else "")),
    }
