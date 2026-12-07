"""Cheap, deterministic story signals for the PostgreSQL live pipeline."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from itertools import combinations
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


_WORD_RE = re.compile(r"[a-z0-9]+")
_CAP_PHRASE_RE = re.compile(r"\b[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3}\b")
_IDENTIFIER_PATTERNS = (
    re.compile(r"\b(?:case|fir|appeal|petition|complaint|suit|writ)\s*(?:no\.?|number)?\s*[:#-]?\s*([a-z0-9-]+\s*/\s*\d{2,4})\b", re.I),
    re.compile(r"\b(?:case|fir|appeal|petition|complaint|suit|writ)\s*(?:no\.?|number)\s*[:#-]?\s*([a-z0-9-]{2,})\b", re.I),
)
_EVENT_GROUPS = {
    "investigation": {"probe", "investigation", "raid", "search", "questioned"},
    "arrest": {"arrest", "arrested", "detained", "booked"},
    "charge": {"charge", "charged", "chargesheet", "indicted", "indictment"},
    "trial": {"trial", "hearing", "testimony", "arguments"},
    "ruling": {"verdict", "ruling", "judgment", "convicted", "acquitted", "acquittal", "sentenced", "bail"},
    "election": {"election", "poll", "vote", "ballot", "constituency", "campaign"},
    "office": {"appointed", "resigned", "minister", "government", "cabinet"},
    "policy": {"bill", "law", "act", "rule", "policy", "provision", "amendment"},
    "business": {"merger", "acquisition", "earnings", "bankruptcy", "launch"},
}
_GENERIC = set(ENGLISH_STOP_WORDS) | {
    "news", "report", "reports", "said", "says", "india", "indian", "latest",
    "today", "year", "years", "new", "case", "court", "city",
}


def _normalise(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).lower()
    value = re.sub(r"[\u2010-\u2015]", "-", value)
    return re.sub(r"\s+", " ", value).strip()


def extract_story_signals(title: str, description: str = "", body: str = "") -> dict:
    lead = f"{title or ''}. {description or ''}"
    searchable = f"{lead} {str(body or '')[:1200]}"
    normal = _normalise(searchable)

    identifiers = set()
    for pattern in _IDENTIFIER_PATTERNS:
        for match in pattern.findall(normal):
            identifiers.add(re.sub(r"\s+", "", match).replace("-", ""))

    entities = {
        _normalise(m.group(0)) for m in _CAP_PHRASE_RE.finditer(lead)
        if len(m.group(0)) >= 6
    }
    words = [w for w in _WORD_RE.findall(_normalise(lead)) if len(w) >= 4 and w not in _GENERIC]
    counts = {}
    for word in words:
        counts[word] = counts.get(word, 0) + 1
    terms = list(sorted(entities, key=lambda x: (-len(x.split()), x)))[:6]
    terms += [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0])) if w not in terms][:12]

    word_set = set(_WORD_RE.findall(normal))
    events = sorted(group for group, vocabulary in _EVENT_GROUPS.items() if word_set & vocabulary)
    election_years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", normal))) if "election" in events else []
    return {
        "identifiers": sorted(identifiers),
        "terms": terms,
        "terms_text": " ".join(terms),
        "events": events,
        "election_years": election_years,
    }


def parse_array(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if str(v).strip()]
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(v) for v in parsed if str(v).strip()]
    except Exception:
        pass
    return [v for v in re.split(r"[,|]", str(value)) if v.strip()]


def lexical_tsquery(terms: Iterable[str], limit: int = 10) -> str:
    """Build a bounded OR query. Multiword entities remain phrase-like via `<->`."""
    parts = []
    for term in list(terms)[:limit]:
        tokens = _WORD_RE.findall(_normalise(term))[:4]
        if not tokens:
            continue
        parts.append(" <-> ".join(tokens) if len(tokens) > 1 else tokens[0])
    return " | ".join(parts)


def focused_story_tsquery(terms: Iterable[str]) -> str:
    return focused_story_query(terms)[0]


def _two_distinct_topics(words: list[str]) -> str:
    """Two hits lie in different halves or both in the same half."""
    if len(words) == 2:
        return f"({words[0]} & {words[1]})"
    middle = len(words) // 2
    left, right = words[:middle], words[middle:]
    clauses = [f"(({' | '.join(left)}) & ({' | '.join(right)}))"]
    clauses.extend(_two_distinct_topics(half) for half in (left, right) if len(half) > 1)
    return "(" + " | ".join(clauses) + ")"


def focused_story_query(terms: Iterable[str]) -> tuple[str, list[str]]:
    """Return the GIN query and its equivalent positive OR arms for exact ranking."""
    terms = list(terms)
    phrases = [t for t in terms if len(_WORD_RE.findall(_normalise(t))) > 1][:6]
    if not phrases:
        return lexical_tsquery(terms), []
    entity_words = {w for p in phrases for w in _WORD_RE.findall(_normalise(p))}
    context = [t for t in terms if len(_WORD_RE.findall(_normalise(t))) == 1
               and t not in entity_words and t not in {"family", "owned", "exploring", "abroad", "latest"}]
    anchors = lexical_tsquery(phrases, limit=6)
    context_query = lexical_tsquery(context)
    anchored = f"({anchors}) & ({context_query})" if context else anchors
    # Capitalization also captures incidental phrases. Allow two independent
    # context terms to retrieve coverage even when that phrase is absent.
    topics = [t for t in dict.fromkeys(context) if re.fullmatch("[a-z]+", t)][:6]
    pairs = [f"({a} & {b})" for a, b in combinations(topics, 2)]
    if not pairs:
        return anchored, []
    # PostgreSQL can discard overlength lexemes during parsing. Let it
    # evaluate the original expression for these unusual imported terms.
    if any(len(w) > 2046 for w in _WORD_RE.findall(anchored) + topics):
        return " | ".join([f"({anchored})", *pairs]), []
    arms = [f"({phrase}) & {word}" for phrase in anchors.split(" | ")
            for word in context_query.split(" | ")]
    return f"({anchored}) | {_two_distinct_topics(topics)}", arms + pairs


def classify_story_match(source: dict, candidate: dict, dense: float, lexical: float,
                         linked: bool = False) -> dict:
    src_ids, cand_ids = set(parse_array(source.get("story_identifiers"))), set(parse_array(candidate.get("story_identifiers")))
    src_terms, cand_terms = set(parse_array(source.get("story_terms_list"))), set(parse_array(candidate.get("story_terms_list")))
    src_years, cand_years = set(parse_array(source.get("story_election_years"))), set(parse_array(candidate.get("story_election_years")))
    id_overlap = src_ids & cand_ids
    conflict = bool(src_ids and cand_ids and not id_overlap) or bool(src_years and cand_years and not (src_years & cand_years))
    term_overlap = src_terms & cand_terms

    if conflict:
        return {"eligible": False, "class": "insufficient", "reason": "conflicting story identifier", "strength": 0.0}
    if id_overlap:
        return {"eligible": True, "class": "direct_development", "reason": "same high-precision story identifier", "strength": 1.0}
    if linked and (term_overlap or dense >= 0.52):
        return {"eligible": True, "class": "direct_development", "reason": "editorially linked with corroborating evidence", "strength": 0.94}
    # Compare the actual subject of the headlines and summaries across sections.
    if not src_ids and (not src_years or src_years & cand_years) and dense >= 0.80:
        from src.retrieval import tokenize
        generic = _GENERIC | {"family", "owned", "exploring", "abroad", "know", "look", "inside"}
        source_words = set(tokenize(f"{source.get('title', '')} {source.get('description', '')}")) - generic
        candidate_words = set(tokenize(f"{candidate.get('title', '')} {candidate.get('description', '')}")) - generic
        shared_words = source_words & candidate_words
        evidence_units = set(shared_words)
        # A person's first and last name are ONE signal, not two independent
        # topic matches. Same-person wedding/business coverage must not qualify
        # for a property feature solely because the name occurs in both leads.
        for phrase in src_terms:
            words = set(tokenize(phrase))
            if len(words) > 1 and words <= shared_words:
                evidence_units.difference_update(words)
                evidence_units.add("phrase:" + phrase)
        if len(evidence_units) >= 2:
            return {"eligible": True, "class": "related_feature",
                    "reason": "strong semantic similarity and shared headline/summary terms: " + ", ".join(sorted(shared_words)[:5]),
                    "shared_words": sorted(shared_words),
                    "strength": min(1.0, dense)}
    return {"eligible": False, "class": "insufficient", "reason": "insufficient absolute story evidence", "strength": 0.0}
