"""Build small, explainable event groups and retrieval keys once per publication."""
from __future__ import annotations

import json
import re
import unicodedata

WORD = re.compile(r"[^\W_]+")
STOP = frozenset("""
the this that with what which and why when where who how can for from over after
before into more are was has had will they have not about his her its here says
said out now today latest live news updates update explained know check india
indian express first new top all you your their amid but also these under after
than them may could should day time year just one two best watch read details
video photos highlights follow result results date link list score scores
in to of on it as at is by an if or be my we me us do so he up no go
other here latest via get gets like would could being than ac com www
""".split())
EXAMS = re.compile(
    r"\b((?:(?:ap|ts|tg)\s+(?:eamcet|eapcet|ecet|icet|tet))|"
    r"jee\s+(?:main|advanced)|neet\s+(?:ug|pg)|cuet\s+(?:ug|pg)|"
    r"cat exam|clat|gate exam|ca final|upsc cse|(?:cbse|icse|isc|jac|bseb|up board)"
    r"(?:\s+(?:class\s+)?(?:8|10|12)(?:th)?)?)\b"
)
CASE_ID = re.compile(r"\b(?:fir|case|appeal|petition|writ)\s*(?:no\.?|number)?\s*[:#-]?\s*(\d{1,9})\s*/\s*(\d{4})\b")
ELECTION = re.compile(r"\b(?:election[s]?|polls|lok sabha|assembly poll)\b")
BALLOT = re.compile(r"\b(?:lok sabha|rajya sabha|assembly|municipal|panchayat)\b")
PERIOD = re.compile(r"\bq([1-4])\s*(?:of\s+)?fy\s*['’]?(\d{2,4})\b")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
GENERIC = {"date", "location", "acronym", "number", "time"}
BROAD_NAMES = {"india", "indian", "delhi", "government", "parliament", "supreme court"}


def words(text: str) -> list[str]:
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def unique(items, n):
    return list(dict.fromkeys(items))[:n]


def terms_from(tokens):
    for word in tokens:
        if not 2 <= len(word) <= 40 or word in STOP or word.isdecimal():
            continue
        # Keep names and the original headline unchanged. Fold simple English
        # plurals only for lexical matching, e.g. payment and payments.
        if (word.isascii() and len(word) >= 5 and word.endswith("s")
                and not word.endswith(("ss", "is", "us", "ies", "ous", "ics"))):
            word = word[:-1]
        yield word


def event_facts(title: str) -> dict:
    raw = title.casefold()
    clean = " ".join(words(raw))
    facts = {}
    years = set(YEAR.findall(clean))
    year = next(iter(years)) if len(years) == 1 else ""
    exams = sorted({m.replace("eapcet", "eamcet").replace("th", "") for m in EXAMS.findall(clean)})
    if exams:
        facts["exam"] = exams[:3]
        if year:
            facts["exam_year"] = [year]
    if ELECTION.search(clean):
        if year:
            facts["election_year"] = [year]
        ballots = BALLOT.findall(clean)
        if ballots:
            facts["ballot"] = unique(ballots, 3)
    cases = CASE_ID.findall(raw)
    if cases:
        facts["case"] = unique((f"{number}/{y}" for number, y in cases), 3)
    quarters = PERIOD.findall(raw)
    if quarters:
        facts["quarter"] = unique((f"q{q}fy{y[-2:]}" for q, y in quarters), 3)
    return facts


def features(title, description="", entities=(), links=()):
    headline = words(title)
    terms = unique(terms_from(headline), 16)
    lead = unique((w for w in terms_from(words(description[:600])) if w not in terms), 16)
    names = []
    for item in entities or ():
        label = str(item["label"]).casefold()
        key = " ".join(words(item.get("entity_key") or item.get("surface") or ""))
        if label not in GENERIC and key not in BROAD_NAMES and 2 <= len(key) <= 100:
            names.append(f"{label[:40]}:{key}")
    names = unique(names, 8)
    facts = event_facts(title)
    groups = ["exam:" + exam + ":" + facts.get("exam_year", ["?"])[0]
              for exam in facts.get("exam", [])]
    groups.extend("case:" + x for x in facts.get("case", []))
    for kind in ("quarter", "election_year"):
        for period in facts.get(kind, []):
            groups.extend(f"{kind}:{period}:{n}" for n in names[:2])
    if isinstance(links, str):
        links = json.loads(links or "[]")
    return {
        "headline": " ".join(headline), "terms": terms, "lead": lead,
        "names": names, "facts": facts, "groups": unique(groups, 4),
        "links": unique((str(x) for x in links or [] if x), 8),
    }


def posting_keys(f):
    # Bounded fanout even on very long articles. Phrases rescue individual common words.
    phrases = ["p:" + a + " " + b for a, b in zip(f["terms"], f["terms"][1:])]
    return (["g:" + x for x in f["groups"][:3]] +
            ["n:" + x for x in f["names"][:3]] + phrases[:3] +
            ["t:" + x for x in f["terms"][:5]])
