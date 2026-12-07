"""Conservative result-level suppression for the experimental profile."""
from hashlib import sha256
from urllib.parse import parse_qsl, urlencode, urlsplit


def duplicate_keys(article):
    keys = set()
    try:
        url = urlsplit(str(article.get("url") or ""))
        if url.scheme in {"http", "https"} and url.netloc and url.path.strip("/"):
            args = [(k, v) for k, v in parse_qsl(url.query, keep_blank_values=True)
                    if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}]
            keys.add(("url", url.netloc.lower(), url.path.rstrip("/"), urlencode(sorted(args))))
    except ValueError:
        pass
    title, lead = (" ".join(str(article.get(k) or "").casefold().split()) for k in ("title", "description"))
    if title and len(lead.split()) >= 12:
        keys.add(("copy", sha256((title + "\0" + lead).encode()).digest()))
    return keys


def distinct_candidates(source, candidates, article):
    seen = duplicate_keys(source)
    for candidate in candidates:
        keys = duplicate_keys(article(candidate))
        if seen.isdisjoint(keys):
            yield candidate
            seen.update(keys)
