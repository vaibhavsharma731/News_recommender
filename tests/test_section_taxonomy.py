"""Taxonomy consistency without changing calibrated scoring constants."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

import config
from src.scoring import boost_parts
from src.taxonomy import ALIASES, TAXONOMY, canonical_slug, classify


@pytest.mark.parametrize("slug,expected", [
    (" INDIA_NEWS ", "india"), ("cms-education-2", "education"),
    ("section-market-news-2", "market"), ("health_3", "health-wellness"),
    ("opinions1234", "opinion"), ("3-things", "3-things"),
    ("Food &amp; Wine", "food-and-wine"), ("unknown-2024", "unknown-2024"),
])
def test_safe_normalization(slug, expected):
    assert canonical_slug(slug) == expected


def test_identity_does_not_collapse_distinct_business_beats():
    assert canonical_slug("market") != canonical_slug("industry")
    assert classify("market")["half_life"] == classify("industry")["half_life"] == 4
    assert classify("ipc")["domain"] == "healthcare-industry"
    assert not classify("")["known"]
    assert not classify("unknown-new-beat")["known"]


def test_disjoint_complete_classification():
    assert not config.FOCUSED_SECTIONS & config.UMBRELLA_SECTIONS
    assert config.FOCUSED_SECTIONS | config.UMBRELLA_SECTIONS == set(TAXONOMY)


def test_aliases_preserve_identical_boost_arithmetic():
    now = datetime(2026, 11, 23, tzinfo=timezone.utc)
    source = dict(id="s", section="india", subsection="delhi", date=now)
    candidate = dict(id="c", section="india", subsection="delhi", date=now-timedelta(days=2.5), page_views=100)
    canonical = boost_parts(source, candidate, 1000, now)
    aliased = boost_parts({**source, "section": "INDIA_NEWS", "subsection": "Delhi-2"},
                         {**candidate, "section": "news-india", "subsection": "DELHI"}, 1000, now)
    assert canonical == aliased
    assert canonical["section"] == config.SECTION_BOOST_UMBRELLA
    assert canonical["recency"] == 1 + (config.RECENCY_MAX_BOOST_MULT-1)*.5


def test_subsection_specific_decay_and_live_override():
    assert config.section_half_life("business", "market") == 4
    assert config.section_half_life("lifestyle", "books-and-literature") == 10
    assert config.section_half_life("education-2") == 5
    assert config.section_half_life("unknown", "unknown") == 3
    now = datetime.now(timezone.utc)
    assert config.recency_boost(now-timedelta(days=.25), now, "lifestyle", True,
                               subsection="books-and-literature") == pytest.approx(1.02)


def test_fingerprint_tracks_aliases_and_decay_values():
    version = config.get_pipeline_version()
    with patch.dict(ALIASES, {"future-cms-slug": "market"}):
        assert config.get_pipeline_version() != version
    assert config.get_pipeline_version() == version
    with patch.dict(config.SECTION_HALF_LIVES, {"market": 5}):
        assert config.get_pipeline_version() != version


def test_response_cache_clears_on_version_change():
    from api.server import RecommendationCache
    cache = RecommendationCache()
    cache.set("article", {"old": True})
    cache.ensure_version(config.get_pipeline_version())
    assert cache.get("article")
    cache.ensure_version("new-taxonomy")
    assert cache.get("article") is None


def test_saved_recommendations_are_filtered_by_version_without_relabelling():
    import uuid
    from db.connection import SessionLocal, set_search_path, reset_search_path
    from db.models import Article, ArticleRecommendation
    from db.repository import ArticleRepository
    aid = "taxonomy-test-" + uuid.uuid4().hex
    bid = aid + "-b"
    try:
        with SessionLocal() as db:
            set_search_path(db, "public")
            db.add_all([Article(id=aid, title="Source"), Article(id=bid, title="Candidate")])
            db.flush()
            db.add(ArticleRecommendation(article_id=aid, recommended_article_id=bid,
                                        rank=1, score=.8, pipeline_version="old-taxonomy"))
            db.flush()
            assert ArticleRepository.get_precomputed_recommendations(db, aid)
            assert not ArticleRepository.get_precomputed_recommendations(
                db, aid, pipeline_version=config.get_pipeline_version())
            assert ArticleRepository.get_precomputed_recommendations(db, aid)[0]["pipeline_version"] == "old-taxonomy"
            db.rollback()
    finally:
        reset_search_path()
