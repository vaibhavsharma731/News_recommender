"""Cheap, deterministic story signals for the PostgreSQL live pipeline."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from itertools import combinations
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


STORY_SIGNAL_VERSION = "v2_idf_acronym"

_WORD_RE = re.compile(r"[a-z0-9]+")
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,5}\b")
# Stop phrases at sentence/clause boundaries and do not swallow trailing possessives.
_CAP_PHRASE_RE = re.compile(r"\b[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){1,3}\b")
_PHRASE_EDGE_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "here", "how", "in", "into", "is", "it", "its", "new",
    "not", "of", "on", "or", "our", "out", "over", "said", "says", "that",
    "the", "their", "this", "to", "under", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with",
}
_ACRONYM_STOP = {
    "ALL", "AND", "ARE", "BUT", "FOR", "HAS", "HER", "HIS", "HOW", "ITS",
    "NEW", "NOT", "NOW", "OUR", "OUT", "THE", "WAS", "WHO", "WHY", "YOU",
}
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


def _clean_phrase(phrase: str) -> str:
    """Strip possessives and leading/trailing stopwords from a captured phrase."""
    raw = re.sub(r"['\u2019]s\b", "", str(phrase or ""))
    tokens = [t for t in _WORD_RE.findall(_normalise(raw)) if len(t) >= 2]
    while tokens and tokens[0] in _PHRASE_EDGE_STOP:
        tokens.pop(0)
    while tokens and tokens[-1] in _PHRASE_EDGE_STOP:
        tokens.pop()
    if len(tokens) == 1:
        tok = tokens[0]
        return tok if (len(tok) >= 4 and tok not in _GENERIC) else ""
    if not tokens or all(t in _GENERIC or t in _PHRASE_EDGE_STOP for t in tokens):
        return ""
    return " ".join(tokens[:4])


def extract_story_signals(
    title: str,
    description: str = "",
    body: str = "",
    idf_lookup: dict[str, float] | None = None,
    corpus_n: int | None = None,
) -> dict:
    title_s = str(title or "")
    desc_s = str(description or "")
    lead = f"{title_s}. {desc_s}"
    searchable = f"{lead} {str(body or '')[:1200]}"
    normal = _normalise(searchable)

    identifiers = set()
    for pattern in _IDENTIFIER_PATTERNS:
        for match in pattern.findall(normal):
            identifiers.add(re.sub(r"\s+", "", match).replace("-", ""))

    # Clean multi-word entity phrases from title (priority) and description.
    title_clean_src = re.sub(r"['\u2019]s\b", "", title_s)
    desc_clean_src = re.sub(r"['\u2019]s\b", "", desc_s)
    phrase_scores: dict[str, float] = {}
    for src_text, weight in ((title_clean_src, 2.5), (desc_clean_src, 1.0)):
        for m in _CAP_PHRASE_RE.finditer(src_text):
            cleaned = _clean_phrase(m.group(0))
            if cleaned and " " in cleaned and len(cleaned) >= 5:
                phrase_scores[cleaned] = phrase_scores.get(cleaned, 0.0) + weight

    phrases = [
        p for p, _ in sorted(phrase_scores.items(), key=lambda kv: (-kv[1], -len(kv[0].split()), kv[0]))
    ][:6]

    # Headline-weighted single words + acronyms (2-6 uppercase chars like AI, EV, RBI, ISRO).
    title_acronyms = {m.group(0).lower() for m in _ACRONYM_RE.finditer(title_s) if m.group(0) not in _ACRONYM_STOP}
    desc_acronyms = {m.group(0).lower() for m in _ACRONYM_RE.finditer(desc_s) if m.group(0) not in _ACRONYM_STOP}
    all_acronyms = title_acronyms | desc_acronyms

    weighted_tf: dict[str, float] = {}
    for text_part, part_w in ((_normalise(title_s), 2.5), (_normalise(desc_s), 1.0)):
        for w in _WORD_RE.findall(text_part):
            if w in _GENERIC or w in _PHRASE_EDGE_STOP:
                continue
            if len(w) >= 4 or w in all_acronyms:
                weighted_tf[w] = weighted_tf.get(w, 0.0) + part_w

    default_idf = math.log(1.0 + max(10, corpus_n or 1000))

    def _term_rank(word: str, tf_w: float) -> float:
        if idf_lookup is not None:
            idf = idf_lookup.get(word, default_idf)
        else:
            idf = 1.0 + 0.15 * min(len(word), 12) + (1.2 if word in all_acronyms else 0.0)
        return tf_w * idf

    ranked_words = [
        w for w, _ in sorted(
            weighted_tf.items(),
            key=lambda kv: (-_term_rank(kv[0], kv[1]), -len(kv[0]), kv[0]),
        )
        if w not in phrases
    ][:12]

    terms = phrases + ranked_words

    word_set = set(_WORD_RE.findall(normal))
    events = sorted(group for group, vocabulary in _EVENT_GROUPS.items() if word_set & vocabulary)
    election_years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", normal))) if "election" in events else []
    return {
        "identifiers": sorted(identifiers),
        "terms": terms,
        "terms_text": " ".join(terms),
        "events": events,
        "election_years": election_years,
        "signal_version": STORY_SIGNAL_VERSION,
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


def focused_story_query(terms: Iterable[str], include_phrase_words: bool = False) -> tuple[str, list[str]]:
    """Return the GIN query and its equivalent positive OR arms for exact ranking."""
    raw_terms = list(terms)
    if include_phrase_words:
        cleaned = []
        seen_t = set()
        for t in raw_terms:
            c = _clean_phrase(t) if " " in str(t) else _normalise(t)
            if c and c not in seen_t:
                cleaned.append(c)
                seen_t.add(c)
        raw_terms = cleaned

    phrases = [t for t in raw_terms if len(_WORD_RE.findall(_normalise(t))) > 1][:6]
    if not phrases:
        return lexical_tsquery(raw_terms), []

    entity_words = {w for p in phrases for w in _WORD_RE.findall(_normalise(p))}
    if include_phrase_words:
        # Keep non-generic phrase words (e.g. vikrant, massey, ambani, antilia, battery)
        # available for 2-term topic pairs while still excluding generic filler.
        extra_words = [
            w for p in phrases for w in _WORD_RE.findall(_normalise(p))
            if (len(w) >= 4 or len(w) >= 2 and w.isalnum()) and w not in _GENERIC and w not in _PHRASE_EDGE_STOP
        ]
        single_terms = [
            t for t in raw_terms if len(_WORD_RE.findall(_normalise(t))) == 1
            and t not in {"family", "owned", "exploring", "abroad", "latest"}
        ]
        context = list(dict.fromkeys(single_terms + extra_words))
        topic_limit = 8
    else:
        context = [t for t in raw_terms if len(_WORD_RE.findall(_normalise(t))) == 1
                   and t not in entity_words and t not in {"family", "owned", "exploring", "abroad", "latest"}]
        topic_limit = 6

    anchors = lexical_tsquery(phrases, limit=6)
    context_query = lexical_tsquery(context)
    anchored = f"({anchors}) & ({context_query})" if context else anchors
    # Capitalization also captures incidental phrases. Allow two independent
    # context terms to retrieve coverage even when that phrase is absent.
    topics = [t for t in dict.fromkeys(context) if re.fullmatch("[a-z0-9]+", t)][:topic_limit]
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


def relaxed_story_tsquery(terms: Iterable[str], limit: int = 6) -> str:
    """Bounded distinctive OR fallback query for rare-term or low-recall anchors."""
    single_words: list[str] = []
    seen = set()
    for t in terms:
        cleaned = _clean_phrase(t) if " " in str(t) else _normalise(t)
        for w in _WORD_RE.findall(cleaned):
            if w in _GENERIC or w in _PHRASE_EDGE_STOP or len(w) < 3:
                continue
            if w not in seen:
                seen.add(w)
                single_words.append(w)
                if len(single_words) >= limit:
                    return " | ".join(single_words)
    return " | ".join(single_words)


def independent_story_terms(source_terms: set[str], candidate_terms: Iterable[str]) -> list[str]:
    """Count a phrase and its component words once. A year alone supplies no subject."""
    other = set(candidate_terms)
    shared = source_terms & other
    phrases = {t for t in source_terms | other if " " in t and set(t.split()) <= shared}
    # Nested phrases such as "New York" and "New York City" are one subject.
    used, distinct = set(), []
    for term in sorted(shared | phrases, key=lambda t: (-len(t), t)):
        words = {w for w in term.split() if not w.isdecimal()}
        if words and words.isdisjoint(used):
            distinct.append(term)
            used.update(words)
    return distinct


def classify_story_match(source: dict, candidate: dict, dense: float, lexical: float,
                         linked: bool = False, lexical_only: bool = False) -> dict:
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
    # Strong lexical corroboration lowers the semantic threshold from 0.80 -> 0.76;
    # lexical_only evaluation checks headline/summary overlap + lexical rank without dense.
    semantic_ok = (dense >= 0.80) or (lexical >= 0.10 and dense >= 0.76) or (lexical_only and lexical > 0.0)
    if not src_ids and (not src_years or src_years & cand_years) and semantic_ok:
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
            strength = min(1.0, dense) if not lexical_only else min(1.0, lexical / (lexical + 0.15))
            return {"eligible": True, "class": "related_feature",
                    "reason": ("lexical match with shared headline/summary terms: " if lexical_only
                               else "strong semantic similarity and shared headline/summary terms: ")
                              + ", ".join(sorted(shared_words)[:5]),
                    "shared_words": sorted(shared_words),
                    "strength": strength}
    return {"eligible": False, "class": "insufficient", "reason": "insufficient absolute story evidence", "strength": 0.0}
