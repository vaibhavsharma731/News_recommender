"""Experimental 5-class relationship ranker (research artifact, default OFF).

The model is imported verbatim from ``level2_ranking_v3_results.zip`` and is
never retrained in this repository.  Loading is fail-closed: if the artifact,
its feature schema, or its class mapping does not match exactly, the ranker
reports **Not Ready** and the live baseline is used unchanged.

The artifact was selected on a validation split; the earlier held-out test was
*worse* than the baseline (NDCG@5 0.7539 vs 0.8519).  It therefore ships
``status="research_only"`` and is disabled by default.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

import config

CLASS_LABELS = ("same_event", "follow_up", "useful_background", "different_event", "unrelated")
# Research gain used for the selected model: probs @ [1, 1, 3/7, 0, 0].
DEFAULT_CLASS_WEIGHTS = tuple(config.LIVE_L2_CLASS_WEIGHTS)

# Fallback schema (verified against the imported artifact).  Loading still checks
# the artifact's own ``columns`` list and refuses on any mismatch.
BASE_FEATURES = [
    "dense_cosine", "bm25_proxy", "bm25_self_ratio", "word_jaccard", "rare_overlap",
    "story_term_overlap", "identifier_overlap", "identifier_conflict",
    "election_year_overlap", "election_year_conflict", "event_group_overlap",
    "same_section", "days_signed_log", "days_abs_log",
]
ENTITY_FEATURES = [
    "entity_jaccard", "entity_rare_overlap", "entity_total_shared",
    "entity_missing_either", "alias_shared",
]
TYPE_FEATURES = [
    f"{label.replace(' ', '_')}_{suffix}"
    for label in config.GLINER_LABELS for suffix in ("shared", "conflict")
]
EXPECTED_COLUMNS = BASE_FEATURES + ENTITY_FEATURES + TYPE_FEATURES


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class RankerState:
    available: bool = False
    ready: bool = False
    reason: str = ""
    model: object = None
    columns: list[str] = field(default_factory=list)
    class_order: list[str] = field(default_factory=list)
    class_weights: tuple[float, ...] = DEFAULT_CLASS_WEIGHTS
    kind: str = ""
    variant: str = ""
    artifact_path: str = ""
    artifact_sha256: str = ""
    manifest: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)
    class_index: list[int] = field(default_factory=list)

    def status(self) -> dict:
        return {
            "available": self.available,
            "ready": self.ready,
            "reason": self.reason or None,
            "status": "research_only",
            "kind": self.kind or None,
            "variant": self.variant or None,
            "columns": list(self.columns),
            "column_count": len(self.columns),
            "class_order": list(self.class_order),
            "class_weights": list(self.class_weights),
            "artifact_sha256": self.artifact_sha256 or None,
            "validation": self.validation,
            "label_quality": self.manifest.get("label_quality"),
            "limitations": self.manifest.get("limitations", []),
            "default_influence": config.LIVE_L2_DEFAULT_INFLUENCE,
            "max_influence": config.LIVE_L2_MAX_INFLUENCE,
            "default_shadow": config.LIVE_L2_DEFAULT_SHADOW,
            "note": ("Uncalibrated research probabilities; not verified editorial labels."
                     if self.ready else (self.reason or "Not ready")),
        }


_state: RankerState | None = None


def reset_ranker() -> None:
    global _state
    _state = None


def get_ranker(*, reload: bool = False) -> RankerState:
    global _state
    if _state is not None and not reload:
        return _state
    _state = _load()
    return _state


def _load() -> RankerState:
    state = RankerState(artifact_path=str(config.LIVE_L2_ARTIFACT))
    if not config.LIVE_L2_ENABLED:
        state.reason = "Experimental ranker is disabled in this deployment."
        return state
    if not os.path.exists(config.LIVE_L2_ARTIFACT):
        state.reason = "Artifact not found; baseline is used."
        return state
    try:
        import joblib
        payload = joblib.load(config.LIVE_L2_ARTIFACT)
    except Exception as exc:  # noqa: BLE001
        state.reason = f"Artifact could not be loaded ({type(exc).__name__}); baseline is used."
        return state

    if not isinstance(payload, dict):
        state.reason = "Artifact is not a metadata dictionary."
        return state
    columns = payload.get("columns")
    class_order = payload.get("class_order")
    model = payload.get("model")
    kind = payload.get("kind")
    if kind != "five_class_xgboost":
        state.reason = f"Unsupported artifact kind: {kind!r}."
        return state
    if not isinstance(columns, list) or list(columns) != EXPECTED_COLUMNS:
        state.reason = ("Artifact feature order does not match the verified 47-column schema; "
                        "baseline is used.")
        return state
    if list(class_order or []) != list(CLASS_LABELS):
        state.reason = "Artifact class order does not match the verified 5-class order."
        return state
    classes = list(getattr(model, "classes_", []))
    if classes != list(range(len(CLASS_LABELS))):
        state.reason = f"Unexpected model class indices {classes}; baseline is used."
        return state
    n_features = getattr(model, "n_features_in_", None)
    if n_features is not None and int(n_features) != len(EXPECTED_COLUMNS):
        state.reason = f"Model expects {n_features} features, not {len(EXPECTED_COLUMNS)}."
        return state
    # Categorical class weights are (1, 1, 3/7, 0, 0); validate they are finite.
    if not all(math.isfinite(float(w)) for w in DEFAULT_CLASS_WEIGHTS):
        state.reason = "Invalid class weights."
        return state

    state.available = True
    state.ready = True
    state.model = model
    state.columns = list(columns)
    state.class_order = list(class_order)
    state.kind = str(kind)
    state.variant = str(payload.get("variant") or "")
    state.class_index = [classes.index(i) for i in range(len(CLASS_LABELS))]
    try:
        state.artifact_sha256 = _sha256(config.LIVE_L2_ARTIFACT)
    except OSError:
        state.artifact_sha256 = ""
    manifest = {}
    try:
        with open(config.LIVE_L2_MANIFEST, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        manifest = {}
    state.manifest = manifest if isinstance(manifest, dict) else {}
    state.validation = {
        "validation_baseline_ndcg5": (state.manifest.get("validation_baseline") or {}).get("ndcg5"),
        "validation_selected_ndcg5": (state.manifest.get("validation_selected") or {}).get("ndcg5"),
        "previous_test_baseline_ndcg5": (state.manifest.get("previous_test_baseline") or {}).get("ndcg5"),
        "previous_test_selected_ndcg5": (state.manifest.get("previous_test_selected") or {}).get("ndcg5"),
        "predict_80_p50_ms": state.manifest.get("predict_80_p50_ms"),
        "predict_80_p95_ms": state.manifest.get("predict_80_p95_ms"),
    }
    if (state.validation["previous_test_selected_ndcg5"] is not None
            and state.validation["previous_test_baseline_ndcg5"] is not None
            and state.validation["previous_test_selected_ndcg5"]
            < state.validation["previous_test_baseline_ndcg5"]):
        state.reason = ("Loaded, but the prior held-out test was worse than baseline; "
                        "research-only and OFF by default.")
    return state


def _matrix(rows: Sequence[dict], columns: Sequence[str]) -> np.ndarray:
    if not rows:
        return np.zeros((0, len(columns)), dtype=np.float32)
    matrix = np.empty((len(rows), len(columns)), dtype=np.float32)
    for r, row in enumerate(rows):
        for c, name in enumerate(columns):
            value = row.get(name, 0.0)
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = 0.0
            if not math.isfinite(number):
                number = 0.0
            matrix[r, c] = number
    return matrix


def predict_proba(feature_rows: Sequence[dict], state: RankerState | None = None) -> np.ndarray:
    """Return probabilities in the verified class order, or an empty array if not ready."""
    state = state or get_ranker()
    if not state.ready or not feature_rows:
        return np.zeros((0, len(CLASS_LABELS)), dtype=np.float32)
    matrix = _matrix(feature_rows, state.columns)
    raw = state.model.predict_proba(matrix)
    # Reorder columns defensively even though loading already verified classes_.
    if list(getattr(state.model, "classes_", [])) != list(range(len(CLASS_LABELS))):
        raw = raw[:, [list(state.model.classes_).index(i) for i in range(len(CLASS_LABELS))]]
    return np.asarray(raw, dtype=np.float32)


def utility(probs: np.ndarray) -> np.ndarray:
    if probs.size == 0:
        return np.zeros((0,), dtype=np.float32)
    weights = np.asarray(DEFAULT_CLASS_WEIGHTS, dtype=np.float32)
    return np.clip(probs @ weights, 0.0, 1.0)


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Average percentile within the bounded candidate pool (never a corpus scan)."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    n = values.size
    if n == 0:
        return values.astype(np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    # Average ties.
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sums = np.zeros(counts.size)
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return (ranks / n).astype(np.float32)


def blend_scores(baseline: np.ndarray, probs: np.ndarray, influence: float) -> tuple[np.ndarray, dict]:
    """Bounded blend of the live baseline with the research utility.

    ``influence == 0`` (or not ready) returns the baseline array untouched, which
    is the contract for "0% == OFF".  Influence is clamped to
    ``config.LIVE_L2_MAX_INFLUENCE``.
    """
    baseline = np.asarray(baseline, dtype=np.float32)
    clamp = max(0.0, min(float(config.LIVE_L2_MAX_INFLUENCE), float(influence)))
    util = utility(probs)
    if probs.size == 0 or clamp <= 0.0:
        return baseline.copy(), {"influence": clamp, "applied": False, "utility": util}
    if util.size != baseline.size:
        return baseline.copy(), {"influence": clamp, "applied": False, "utility": util,
                                 "reason": "utility size mismatch"}
    util_pct = percentile_rank(util)
    blended = (1.0 - clamp) * baseline + clamp * util_pct
    return blended.astype(np.float32), {
        "influence": clamp,
        "applied": clamp > 0.0,
        "utility": util,
        "utility_percentile": util_pct,
    }


def apply_shadow(baseline: np.ndarray, probs: np.ndarray) -> dict:
    """Shadow mode computes everything but never changes the baseline ordering."""
    util = utility(probs)
    util_pct = percentile_rank(util) if util.size else util
    order = np.argsort(-util, kind="stable") if util.size else np.array([], dtype=int)
    return {
        "mode": "shadow",
        "utility": util,
        "utility_percentile": util_pct,
        "predicted_order": [int(i) for i in order],
        "baseline": np.asarray(baseline, dtype=np.float32),
    }
