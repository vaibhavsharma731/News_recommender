"""Offline research only. Live requests and workers never import this module.

The five-class artifact from level2_ranking_v3_results.zip scored below the
baseline on held-out data (NDCG@5 0.7539 vs 0.8519). Offline reproduction
requires xgboost==3.1.3 and the original 47 feature definitions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config
from src.entities import entity_aliases
from src.live_features import _group_entities

_ARTIFACT_DIR = config.ROOT / "models" / "experimental_ranker"
_ARTIFACT = _ARTIFACT_DIR / "experimental_ranker.joblib"
_MANIFEST = _ARTIFACT_DIR / "manifest.json"
_MAX_INFLUENCE = 0.30

CLASS_LABELS = ("same_event", "follow_up", "useful_background", "different_event", "unrelated")
# Research gain used for the selected model: probs @ [1, 1, 3/7, 0, 0].
DEFAULT_CLASS_WEIGHTS = (1.0, 1.0, 3.0 / 7.0, 0.0, 0.0)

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
            "max_influence": _MAX_INFLUENCE,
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
    state = RankerState(artifact_path=str(_ARTIFACT))
    if not os.path.exists(_ARTIFACT):
        state.reason = "Artifact not found; baseline is used."
        return state
    try:
        import joblib
        payload = joblib.load(_ARTIFACT)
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
        state.artifact_sha256 = _sha256(_ARTIFACT)
    except OSError:
        state.artifact_sha256 = ""
    manifest = {}
    try:
        with open(_MANIFEST, "r", encoding="utf-8") as handle:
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
    ``_MAX_INFLUENCE``.
    """
    baseline = np.asarray(baseline, dtype=np.float32)
    clamp = max(0.0, min(float(_MAX_INFLUENCE), float(influence)))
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


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = set(ENGLISH_STOP_WORDS) - {"no", "not", "never", "without"}


def tokens(text: str) -> set[str]:
    return {w for w in _TOKEN_RE.findall(str(text or "").lower()) if len(w) >= 2 and w not in _STOP}


def _jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / max(1, len(union))


def _as_set(values) -> set:
    return {str(v) for v in (values or []) if str(v)}


def _gap_days(source_date, cand_date) -> float | None:
    if source_date is None or cand_date is None:
        return None
    try:
        return (cand_date - source_date).total_seconds() / 86400.0
    except (TypeError, AttributeError):
        return None


def check_feature_parity(
    candidates: Sequence[dict],
    *,
    idf_lookup: dict | None,
    entity_df: dict[str, int] | None,
    corpus_n: int | None,
) -> tuple[bool, str | None]:
    """Verify that corpus-level BM25/IDF/entity-DF inputs are present for Level 2.

    Verify against the original inputs before running offline predictions.
    """
    if idf_lookup is None or not corpus_n or int(corpus_n) <= 0:
        return (
            False,
            "Level 2 unavailable: corpus BM25/IDF statistics are required; "
            "ts_rank_cd substitution is disabled.",
        )
    if entity_df is None:
        return (
            False,
            "Level 2 unavailable: corpus entity document-frequency statistics are required; "
            "candidate-pool DF substitution is disabled.",
        )
    if candidates and not all(
        c.get("bm25_raw") is not None and c.get("self_bm25") is not None
        for c in candidates
    ):
        return (
            False,
            "Level 2 unavailable: candidate corpus BM25 scores (bm25_raw/self_bm25) are missing; "
            "ts_rank_cd substitution is disabled.",
        )
    return True, None


def build_feature_rows(source: dict, candidates: Sequence[dict],
                       source_entities: Sequence[dict] | None,
                       candidate_entities: dict[str, Sequence[dict]],
                       *, columns: Sequence[str], idf_lookup: dict | None = None,
                       entity_df: dict[str, int] | None = None,
                       corpus_n: int | None = None) -> list[dict]:
    """Return one feature dict per candidate in the artifact's column order."""
    src_ent = _group_entities(source_entities or [])
    cand_ent = {str(cid): _group_entities(rows or []) for cid, rows in candidate_entities.items()}
    n_corpus = max(1, int(corpus_n or 0))
    idf_map = idf_lookup or {}
    edf_map = entity_df or {}

    def word_idf(word: str) -> float:
        # Exact training definition: 0.0 for OOV terms not in corpus vocabulary.
        return float(idf_map[word]) if word in idf_map else 0.0

    def entity_idf(key: str) -> float:
        df = int(edf_map.get(key, 0))
        return math.log1p((n_corpus - df + 0.5) / (df + 0.5))

    source_words = tokens(f"{source.get('title') or ''}. {source.get('description') or ''}")
    source_terms = _as_set(source.get("story_terms_list"))
    source_ids = _as_set(source.get("story_identifiers"))
    source_years = _as_set(source.get("story_election_years"))
    source_events = _as_set(source.get("story_events"))
    source_aliases = set().union(*(entity_aliases(k) for k in src_ent["all"])) if src_ent["all"] else set()

    rows: list[dict] = []
    for cand in candidates:
        cid = str(cand.get("id"))
        grouped = cand_ent.get(cid, _empty_grouped())
        cand_words = tokens(f"{cand.get('title') or ''}. {cand.get('description') or ''}")
        cand_terms = _as_set(cand.get("story_terms_list"))
        cand_ids = _as_set(cand.get("story_identifiers"))
        cand_years = _as_set(cand.get("story_election_years"))
        cand_events = _as_set(cand.get("story_events"))
        common = source_words & cand_words
        union = source_words | cand_words

        shared_ids = source_ids & cand_ids
        shared_years = source_years & cand_years
        gap = _gap_days(source.get("date"), cand.get("date"))

        u1, u2 = set(src_ent["all"]), set(grouped["all"])
        shared_entities = u1 & u2
        entity_union = u1 | u2
        cand_aliases = set().union(*(entity_aliases(k) for k in u2)) if u2 else set()

        bm25_raw = cand.get("bm25_raw")
        self_bm25 = cand.get("self_bm25")
        if bm25_raw is not None and self_bm25 is not None:
            bm25_proxy = max(0.0, float(bm25_raw))
            bm25_ratio = bm25_proxy / max(float(self_bm25), 1e-6)
        else:
            bm25_proxy = 0.0
            bm25_ratio = 0.0

        row = {
            "dense_cosine": float(cand.get("dense_score") or 0.0),
            "bm25_proxy": bm25_proxy,
            "bm25_self_ratio": bm25_ratio,
            "word_jaccard": _jaccard(source_words, cand_words),
            "rare_overlap": (sum(word_idf(w) for w in common)
                             / max(1e-8, sum(word_idf(w) for w in union))),
            "story_term_overlap": _jaccard(source_terms, cand_terms),
            "identifier_overlap": float(len(shared_ids)),
            "identifier_conflict": int(bool(source_ids and cand_ids and not shared_ids)),
            "election_year_overlap": float(len(shared_years)),
            "election_year_conflict": int(bool(source_years and cand_years and not shared_years)),
            "event_group_overlap": _jaccard(source_events, cand_events),
            "same_section": int(str(source.get("section") or "") == str(cand.get("section") or "")),
            "days_signed_log": (math.copysign(math.log1p(abs(gap)), gap) if gap is not None else 0.0),
            "days_abs_log": (math.log1p(abs(gap)) if gap is not None else 0.0),
            "entity_jaccard": _jaccard(u1, u2),
            "entity_rare_overlap": (sum(entity_idf(k) for k in shared_entities)
                                    / max(1e-8, sum(entity_idf(k) for k in entity_union))),
            "entity_total_shared": float(len(shared_entities)),
            "entity_missing_either": int(not u1 or not u2),
            "alias_shared": float(len(source_aliases & cand_aliases)),
        }
        for label in config.GLINER_LABELS:
            key = label.replace(" ", "_")
            a, b = src_ent["by_label"].get(label, set()), grouped["by_label"].get(label, set())
            row[f"{key}_shared"] = float(len(a & b))
            row[f"{key}_conflict"] = int(bool(a and b and not (a & b)))
        rows.append(row)
    # Guarantee the exact artifact order (missing → 0.0 by the matrix builder).
    return [{name: row.get(name, 0.0) for name in columns} for row in rows]


def _empty_grouped() -> dict:
    return {"all": set(), "by_label": {}}
