"""Audited CMS taxonomy. Identity aliases do not collapse different beats.

Decay assignments are editorial policy, informed by corpus/title inspection, not
claims of measured optimal half-lives. Unknown slugs remain explicitly unknown.
"""
import hashlib
import html
import json
import re
import unicodedata

NORMALIZATION_VERSION = "cms_slug_v1"
TAXONOMY = {}


def _group(domain, coherence, days, slugs):
    for slug in slugs.split():
        if slug in TAXONOMY:
            raise ValueError(f"Duplicate taxonomy slug: {slug}")
        TAXONOMY[slug] = {"domain": domain, "coherence": coherence, "half_life": days}


_group("breaking", "umbrella", .25, "live-blog breaking latest-updates happening-now")
_group("digest", "umbrella", 1., "news-today")
_group("trending", "focused", 1., "trending puzzles-and-games viral-videos trending-in-india trending-globally")
_group("sports", "focused", 1.5, "sports cricket football badminton chess hockey tennis golf motor-sport sport-others")
_group("hard-news", "umbrella", 2.5,
       "india cities delhi mumbai chandigarh pune bangalore ahmedabad kolkata lucknow hyderabad chennai patna thiruvananthapuram jaipur regional gujarat-special")
_group("politics", "focused", 2.5, "elections politics")
_group("world", "umbrella", 3., "world us-news")
_group("archive", "umbrella", 3., "archive miscellaneous uncategorized news-video video-detail video 3-things 40-years-ago")
_group("entertainment", "focused", 3.,
       "entertainment bollywood movies casually-obsessed tamil telugu malayalam hollywood korean television web-series movie-review english-movie-review pop-bollywood-music entertainment-others star-spotlight")
_group("astrology", "focused", 2., "horoscope")
_group("business", "focused", 4.,
       "business market industry money economy budget commodities trade-trends sme fe-best-banks banking-and-finance companies aviation media-updates food-retail fb-equipment")
_group("policy", "umbrella", 4., "policy")
_group("technology", "focused", 4.,
       "technology sci-tech tech-trends digital-india artificial-intelligence tech-reviews gaming web techook laptops science")
_group("political-analysis", "focused", 4., "political-pulse delhi-confidential")
_group("legal", "focused", 5., "legal")
_group("education-careers", "focused", 5., "education jobs-career jobs study-abroad learning")
_group("service-information", "focused", 5., "passport-visa aadhaar-card pan-card")
_group("sponsored", "umbrella", 5.,
       "brand-story in-collaboration sponsored brand-initiative branded-content media-partnerships sponsored-corporateheroes")
_group("healthcare-industry", "focused", 5.,
       "healthcare in-imaging strategy tracker best-of-east baddi-special cleanroom hospiinfra hospital-infra radiology packaging-special cphi-india p-mec-india lab-next medical-tourism-special genetic-diagnostics-special medicall ipc cardiac-care-special diagnostic-special")
_group("events", "umbrella", 2.5, "upcoming-events happening-hotspot upcoming-special")
_group("explainers", "focused", 7.,
       "explained upsc-current-affairs upsc-essentials what-is did-you-know knowledge explained-economics explained-global explained-law explained-sci-tech explained-history explained-ai explained-health explained-climate explained-culture explained-politics explained-sports")
_group("opinion", "focused", 7., "opinion editorials columns editors-note fresh-take first-take idea-exchange")
_group("long-form", "focused", 7.,
       "express-exclusive long-reads eye express-sunday-eye express-investigations people cover-story e-p-unny-cartoons-gallery")
_group("lifestyle", "focused", 7.,
       "lifestyle health-wellness fitness food parenting love-matters research travel sustainability spa-wellness-world destination-of-the-week chefs-platter high-spirits restaurant-of-the-week bakery-focus interiors-designs unique-hotels we-blog weekend luxury bt-and-mice womens-day world-breastfeeding-week special-focus-public-health backwaters blog feelings food-and-wine pets-and-animals fashion art-and-culture life-positive")
# 'life' is a large mixed science/technology/lifestyle CMS feed, verified by titles.
_group("features", "umbrella", 7., "life top-10")
_group("travel", "focused", 7., "edge")
_group("literature", "focused", 10., "books-and-literature")

ALIASES = {
    "india-news": "india", "world-news": "world", "news-archive": "archive",
    "sports-gallery": "sports", "entertainment-gallery": "entertainment",
    "lifestyle-gallery": "lifestyle", "life-style": "lifestyle",
    "health-and-wellness": "health-wellness", "health": "health-wellness",
    "legal-news": "legal", "markets": "market", "editorial": "editorials",
    "opinions1234": "opinion", "opinions": "opinion", "tech": "technology",
    "ai": "artificial-intelligence", "bengaluru": "bangalore",
    "food-wine": "food-and-wine", "pets-animals": "pets-and-animals",
    "love-matters-with-leeza-mangaldas": "love-matters", "latest-news": "news-today",
}


def normalize_slug(value):
    value = unicodedata.normalize("NFKC", html.unescape(str(value or ""))).strip().lower()
    value = value.replace("&", " and ")
    return re.sub(r"[^\w]+", "-", value.replace("_", "-"), flags=re.UNICODE).strip("-")


def canonical_slug(value):
    slug = normalize_slug(value)
    if slug in TAXONOMY or slug in ALIASES:
        return ALIASES.get(slug, slug)
    # Strip CMS decoration only when the result is a known editorial identity.
    variants = [re.sub(r"-\d+$", "", slug)]
    for prefix in ("news-", "section-", "category-", "cms-"):
        if slug.startswith(prefix):
            variants.append(slug[len(prefix):])
    for suffix in ("-news", "-section", "-category"):
        if slug.endswith(suffix):
            variants.append(slug[:-len(suffix)])
    for variant in variants:
        if variant != slug:
            resolved = canonical_slug(variant)
            if resolved in TAXONOMY:
                return resolved
    return slug


def classify(section, subsection=None):
    key = canonical_slug(section)
    entry = TAXONOMY.get(key)
    return {"canonical": key, "known": entry is not None,
            **(entry or {"domain": "unknown", "coherence": "umbrella", "half_life": 3.0}),
            "subsection": canonical_slug(subsection)}


def fingerprint():
    payload = {"normalization": NORMALIZATION_VERSION, "taxonomy": TAXONOMY, "aliases": ALIASES}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
