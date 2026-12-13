"""Live feature construction and conservative entity adjustment.

The 47-column vector is built in the **exact order stored in the imported
artifact**.  Values use production live signals where the research notebook used
an offline proxy; each substitution is documented in ``docs/LIVE_ENTITY_L2.md``.

Nothing here performs retrieval or a corpus scan.  It only transforms the
bounded candidate pool the live path has already loaded.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config
from src.entities import entity_aliases

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = set(ENGLISH_STOP_WORDS) - {"no", "not", "never", "without"}
_GENERIC_ENTITY_LABELS = {"date", "acronym", "location"}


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

    Silently substituting ``ts_rank_cd`` or candidate-pool statistics produces
    numerically incompatible features; when corpus stats are absent (e.g.
    ``NEWSREC_LIVE_BM25=0``), Level 2 stays unavailable.
    """
    if idf_lookup is None or not corpus_n or int(corpus_n) <= 0:
        return (
            False,
            "Level 2 unavailable: corpus BM25/IDF statistics (NEWSREC_LIVE_BM25=1) are required; "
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


# ─── Conservative entity adjustment (independent of the L2 artifact) ────────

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
