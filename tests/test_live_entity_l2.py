"""Live entity intelligence and experimental 5-class ranker behaviour.

These tests exercise the real DB-backed live path with *synthetic* entities
inserted directly, so they do not need the GLiNER runtime.  The neural model is
only used at ingestion; requests must never extract entities.
"""
import json
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

import config
from api.server import app, invalidate_dataset_runtime
from db.connection import SessionLocal, set_search_path
from db.dataset_repository import DatasetRepository
from db.entities import (
    bulk_replace_entities,
    entity_backfill_candidates,
    entity_count_candidates,
    entity_stats,
    set_article_entity_status,
)
from db.repository import ArticleRepository

client = TestClient(app)


def _vec(cosine=None):
    if cosine is None:
        return None
    v = np.zeros(384, dtype=np.float32)
    v[0] = cosine
    v[1] = max(0.0, 1.0 - cosine * cosine) ** 0.5
    return v.tolist()


def _row(aid, title, desc, date, cosine, section="india"):
    return {
        "id": aid, "title": title, "description": desc, "body": desc,
        "section": section, "subsection": "", "date": date, "url": "", "image": "",
        "is_live": False, "premium": False, "page_views": 10, "unique_users": 5,
        "linked_ids": json.dumps([]), "text_embed": f"{title}. {desc}",
        "text_bm25": f"{title}. {desc}", "text_rerank": "", "embedding": _vec(cosine),
        "embed_token_count": 0, "rerank_token_count": 0, "is_truncated": False,
        "recipe_version": "fixture",
    }


def _entities(*pairs):
    return [{"entity_key": key, "surface": key.title(), "label": label, "score": 0.9}
            for label, key in pairs]


@pytest.fixture(autouse=True)
def _reset_ranker():
    from src.experimental_ranker import reset_ranker
    reset_ranker()
    yield
    reset_ranker()


@pytest.fixture
def entity_dataset():
    dataset_id = f"live_entity_{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        ds = DatasetRepository.create_dataset(db, "Live Entity Fixture", dataset_id=dataset_id, pipeline_type="live")
        set_search_path(db, ds["schema_name"])
        rows = [
            _row("source", "Person Alpha booked in Mumbai narcotics Case No 42/2014", "Court opens proceedings", "2014-05-01", 1.0),
            _row("same_2026", "Court acquits Person Alpha in Case No 42/2014", "Final ruling in the Mumbai proceeding", "2026-01-10", .83),
            _row("same_2015", "Chargesheet filed in Case No 42/2014", "Person Alpha faces next stage in court", "2015-02-01", .78),
            _row("weak", "Mumbai reports rise in narcotics cases", "General enforcement report", "2026-02-01", .70),
        ]
        ArticleRepository.bulk_upsert_articles_fast(db, rows)
        bulk_replace_entities(db, "source", _entities(
            ("person", "person alpha"), ("organization", "mumbai police")))
        bulk_replace_entities(db, "same_2026", _entities(
            ("person", "person alpha"), ("organization", "mumbai police")))
        bulk_replace_entities(db, "same_2015", _entities(("person", "person alpha")))
        bulk_replace_entities(db, "weak", _entities(("organization", "other agency")))
        for aid, count in (("source", 2), ("same_2026", 2), ("same_2015", 1), ("weak", 1)):
            set_article_entity_status(db, aid, "ok", count=count)
        db.commit()
    invalidate_dataset_runtime(dataset_id)
    yield dataset_id
    with SessionLocal() as db:
        DatasetRepository.delete_dataset(db, dataset_id)
    invalidate_dataset_runtime(dataset_id)


def _request(dataset, **extra):
    body = {"article_id": "source", "dataset": dataset, "method": "hybrid",
            "top_k": 10, "diversify": True, "calibrate": True, "fresh_live_run": True,
            "as_of": "2026-11-22T00:00:00Z"}
    body.update(extra)
    return client.post("/api/recommend", json=body)


def _ids(payload):
    return [r["article"]["id"] for r in payload["recommendations"]]


def test_flags_off_match_implicit_baseline(entity_dataset):
    implicit = _request(entity_dataset)
    explicit = _request(entity_dataset, use_entity_ranking=False,
                        use_experimental_ranker=False)
    assert implicit.status_code == explicit.status_code == 200
    assert _ids(implicit.json()) == _ids(explicit.json())
    assert implicit.json()["effective_settings"]["entity_status"] == "disabled"
    assert implicit.json()["effective_settings"]["l2_mode"] == "off"
    assert all("entity_adjustment" not in r for r in implicit.json()["recommendations"])


def test_entity_ranking_is_bounded_and_evidenced(entity_dataset):
    baseline = _request(entity_dataset, use_entity_ranking=False).json()
    boosted = _request(entity_dataset, use_entity_ranking=True, entity_strength=1.0).json()
    assert boosted["effective_settings"]["entity_status"] == "active"
    assert boosted["entity_diagnostics"]["adjustments"] > 0

    base_scores = {r["article"]["id"]: r["boosted_score"] for r in baseline["recommendations"]}
    for rec in boosted["recommendations"]:
        evidence = rec["evidence"]["entity_adjustment"]
        assert evidence["applied"] in (True, False)
        assert evidence["multiplier"] <= 1.0 + config.LIVE_ENTITY_MAX_BOOST + 1e-9
        assert evidence["multiplier"] >= 1.0 - config.LIVE_ENTITY_MAX_PENALTY - 1e-9
        aid = rec["article"]["id"]
        if aid in base_scores and evidence.get("applied"):
            # The adjustment is applied to the live relevance, so a reordered
            # result may carry a different pre-adjustment score; bound the ratio
            # only when the ordering did not change.
            if _ids(baseline).index(aid) == _ids(boosted).index(aid):
                assert rec["boosted_score"] <= base_scores[aid] * (1.0 + config.LIVE_ENTITY_MAX_BOOST) + 1e-6


def test_entity_strength_zero_is_exactly_off(entity_dataset):
    disabled = _request(entity_dataset, use_entity_ranking=False).json()
    zero = _request(entity_dataset, use_entity_ranking=True, entity_strength=0.0).json()
    assert _ids(disabled) == _ids(zero)
    assert zero["entity_diagnostics"]["adjustments"] == 0


def test_missing_entities_do_not_guess(entity_dataset):
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, entity_dataset)
        set_search_path(db, ds["schema_name"])
        db.execute(__import__("sqlalchemy").text(
            "DELETE FROM article_entities WHERE article_id = 'source'"))
        db.commit()
    invalidate_dataset_runtime(entity_dataset)
    data = _request(entity_dataset, use_entity_ranking=True).json()
    assert data["effective_settings"]["entity_status"] in {"no_source_entities", "unavailable"}
    assert data["entity_diagnostics"]["adjustments"] == 0
    baseline = _request(entity_dataset, use_entity_ranking=False).json()
    assert _ids(data) == _ids(baseline)


def test_l2_not_ready_uses_baseline(entity_dataset, monkeypatch):
    monkeypatch.setattr(config, "LIVE_L2_ENABLED", True)
    monkeypatch.setattr(config, "LIVE_L2_ARTIFACT", "models/does_not_exist.joblib")
    from src.experimental_ranker import reset_ranker
    reset_ranker()

    baseline = _request(entity_dataset, use_experimental_ranker=False).json()
    data = _request(entity_dataset, use_experimental_ranker=True,
                    experimental_influence=0.10, experimental_shadow=False).json()
    assert data["effective_settings"]["l2_status"] == "not_ready"
    assert data["effective_settings"]["l2_mode"] == "off"
    assert _ids(data) == _ids(baseline)


def _enable_bm25(dataset_id: str, monkeypatch):
    from db.live_bm25 import ensure_live_bm25
    monkeypatch.setattr(config, "BUILD_LIVE_BM25", True)
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, dataset_id)
        ensure_live_bm25(db, ds["schema_name"])
        db.commit()


def test_l2_refuses_incompatible_features_without_bm25(entity_dataset, monkeypatch):
    monkeypatch.setattr(config, "LIVE_L2_ENABLED", True)
    monkeypatch.setattr(config, "BUILD_LIVE_BM25", False)
    from src.experimental_ranker import reset_ranker
    reset_ranker()

    baseline = _request(entity_dataset, use_experimental_ranker=False).json()
    data = _request(entity_dataset, use_experimental_ranker=True,
                    experimental_influence=0.10, experimental_shadow=True).json()
    assert data["effective_settings"]["l2_mode"] == "off"
    assert data["effective_settings"]["l2_status"] == "incompatible_features"
    assert _ids(data) == _ids(baseline)


def test_l2_shadow_never_reorders(entity_dataset, monkeypatch):
    _enable_bm25(entity_dataset, monkeypatch)
    monkeypatch.setattr(config, "LIVE_L2_ENABLED", True)
    from src.experimental_ranker import reset_ranker
    reset_ranker()

    baseline = _request(entity_dataset, use_experimental_ranker=False).json()
    shadow = _request(entity_dataset, use_experimental_ranker=True,
                      experimental_influence=0.10, experimental_shadow=True).json()
    assert shadow["effective_settings"]["l2_mode"] == "shadow"
    assert _ids(shadow) == _ids(baseline)
    assert shadow["l2_diagnostics"]["status"] == "shadow"


def test_l2_zero_influence_is_off(entity_dataset, monkeypatch):
    _enable_bm25(entity_dataset, monkeypatch)
    monkeypatch.setattr(config, "LIVE_L2_ENABLED", True)
    from src.experimental_ranker import reset_ranker
    reset_ranker()

    baseline = _request(entity_dataset, use_experimental_ranker=False).json()
    zero = _request(entity_dataset, use_experimental_ranker=True,
                    experimental_influence=0.0, experimental_shadow=False).json()
    assert zero["effective_settings"]["l2_mode"] == "off"
    assert _ids(zero) == _ids(baseline)


def test_l2_active_is_bounded(entity_dataset, monkeypatch):
    _enable_bm25(entity_dataset, monkeypatch)
    monkeypatch.setattr(config, "LIVE_L2_ENABLED", True)
    from src.experimental_ranker import reset_ranker
    reset_ranker()

    data = _request(entity_dataset, use_experimental_ranker=True,
                    experimental_influence=0.10, experimental_shadow=False).json()
    assert data["effective_settings"]["l2_mode"] == "active"
    assert data["l2_diagnostics"]["mode"] == "active"
    influence = data["effective_settings"]["l2_influence"]
    assert 0.0 < influence <= config.LIVE_L2_MAX_INFLUENCE
    for rec in data["recommendations"]:
        if rec.get("l2_applied"):
            assert 0.0 <= rec["l2_utility"] <= 1.0
            assert len(rec["l2_probabilities"]) == 5


def test_cache_token_covers_every_feature_switch(monkeypatch):
    from api.server import _live_cache_feature_token, _live_feature_settings, RecommendRequest
    base = _live_cache_feature_token(_live_feature_settings(RecommendRequest(article_id="a")))
    tokens = {
        _live_cache_feature_token(_live_feature_settings(RecommendRequest(article_id="a", use_entity_ranking=True))),
        _live_cache_feature_token(_live_feature_settings(RecommendRequest(article_id="a", entity_strength=0.5))),
        _live_cache_feature_token(_live_feature_settings(RecommendRequest(article_id="a", use_experimental_ranker=True))),
        _live_cache_feature_token(_live_feature_settings(RecommendRequest(
            article_id="a", use_experimental_ranker=True, experimental_influence=0.2))),
        _live_cache_feature_token(_live_feature_settings(RecommendRequest(
            article_id="a", use_experimental_ranker=True, experimental_shadow=False))),
    }
    assert base not in tokens
    assert len(tokens) == 5
    # retrieval_mode is part of the outer cache key, not the feature token.
    from api.server import _live_feature_settings as _settings
    assert _settings(RecommendRequest(article_id="a", retrieval_mode="dense_only"))["entity_requested"] == \
        _settings(RecommendRequest(article_id="a"))["entity_requested"]


def test_entity_backfill_selection_and_status(entity_dataset):
    from sqlalchemy import text
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, entity_dataset)
        set_search_path(db, ds["schema_name"])
        # Contradict the stored status so the selection has work to do.
        db.execute(text("UPDATE articles SET entity_signal_version = NULL WHERE id = 'weak'"))
        db.commit()
        assert "weak" in entity_backfill_candidates(db, version=config.ENTITY_EXTRACTION_VERSION, limit=10)
        assert entity_count_candidates(db, version=config.ENTITY_EXTRACTION_VERSION) >= 1

        set_article_entity_status(db, "weak", "no_entities", count=0)
        db.commit()
        # A no-entity success is on the current version and must not be retried.
        assert "weak" not in entity_backfill_candidates(db, version=config.ENTITY_EXTRACTION_VERSION, limit=10)
        assert entity_stats(db)["no_entities"] >= 1

        set_article_entity_status(db, "weak", "failed", count=0, error="timeout")
        db.commit()
        assert "weak" in entity_backfill_candidates(db, version=config.ENTITY_EXTRACTION_VERSION,
                                                    limit=10, retry_failed=True)
        assert "weak" not in entity_backfill_candidates(db, version=config.ENTITY_EXTRACTION_VERSION,
                                                        limit=10, retry_failed=False)

        stats = entity_stats(db)
        assert stats["total"] == 4
        assert stats["failed"] >= 1


def test_gliner_client_partial_batch_failure_and_cancellation(monkeypatch):
    from src.entities import (
        EntityExtractionCancelled,
        GLiNERClient,
        RemoteEntityWorkerError,
    )

    calls = {"post": 0, "local": 0}

    def fake_post(texts, batch_size, *, ids=None, cancel_check=None):
        calls["post"] += 1
        if calls["post"] == 1:
            return [[{"text": "Supreme Court", "label": "organization", "score": 0.9}] for _ in texts]
        raise RemoteEntityWorkerError("simulated batch 2 outage")

    # 1. With cpu_fallback=False, never returns partial truncated list.
    strict_client = GLiNERClient("https://example.invalid", cpu_fallback=False)
    monkeypatch.setattr(strict_client, "_post", fake_post)
    with pytest.raises(RemoteEntityWorkerError):
        strict_client.extract(["a", "b", "c", "d"], batch_size=2)

    # 2. With cpu_fallback=True, preserves batch 1 and runs local only on batch 2.
    calls["post"] = 0
    fb_client = GLiNERClient("https://example.invalid", cpu_fallback=True)
    monkeypatch.setattr(fb_client, "_post", fake_post)

    def fake_local(texts):
        calls["local"] += len(texts)
        return [[{"text": "Mumbai", "label": "location", "score": 0.8}] for _ in texts]

    monkeypatch.setattr(fb_client, "_local_extract", fake_local)
    out = fb_client.extract(["a", "b", "c", "d"], batch_size=2)
    assert len(out) == 4
    assert calls["local"] == 2
    assert out[0][0]["entity_key"] == "supreme court"
    assert out[2][0]["entity_key"] == "mumbai"

    # 3. Cancellation raises immediately without fallback.
    fb_client.cancel()
    with pytest.raises(EntityExtractionCancelled):
        fb_client.extract(["a", "b"], batch_size=2)


def test_l2_feature_parity_against_research_definitions(monkeypatch):
    import math
    from datetime import datetime, timezone
    from src.experimental_ranker import EXPECTED_COLUMNS, get_ranker, predict_proba, reset_ranker
    from src.live_features import build_feature_rows, tokens

    monkeypatch.setattr(config, "LIVE_L2_ENABLED", True)
    reset_ranker()
    ranker = get_ranker()
    assert ranker.ready

    corpus_n = 100
    idf_lookup = {"supreme": 2.4, "court": 1.8, "mumbai": 2.1, "narcotics": 3.5, "case": 1.2}
    entity_df = {"supreme court": 4, "mumbai": 12, "narcotics control bureau": 2}

    source = {
        "id": "src",
        "title": "Supreme Court hears Mumbai narcotics case",
        "description": "Court reviews appeal",
        "section": "india",
        "date": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "story_terms_list": ["supreme court", "narcotics"],
        "story_identifiers": ["42/2014"],
        "story_election_years": [],
        "story_events": ["case_42"],
    }
    cand = {
        "id": "cand1",
        "title": "Supreme Court adjourns Mumbai narcotics case",
        "description": "Next hearing next week",
        "section": "india",
        "date": datetime(2026, 1, 4, tzinfo=timezone.utc),
        "dense_score": 0.84,
        "bm25_raw": 14.2,
        "self_bm25": 28.4,
        "story_terms_list": ["supreme court", "narcotics"],
        "story_identifiers": ["42/2014"],
        "story_election_years": [],
        "story_events": ["case_42"],
    }
    src_ents = _entities(("organization", "supreme court"), ("location", "mumbai"))
    cand_ents = {"cand1": _entities(("organization", "supreme court"), ("organization", "narcotics control bureau"))}

    prod_rows = build_feature_rows(
        source, [cand], src_ents, cand_ents,
        columns=ranker.columns, idf_lookup=idf_lookup, entity_df=entity_df, corpus_n=corpus_n,
    )
    row = prod_rows[0]

    # Exact research notebook definitions
    wa = tokens(f"{source['title']}. {source['description']}")
    wb = tokens(f"{cand['title']}. {cand['description']}")
    wi = lambda w: float(idf_lookup[w]) if w in idf_lookup else 0.0
    expected_rare = sum(wi(w) for w in (wa & wb)) / max(1e-8, sum(wi(w) for w in (wa | wb)))
    u1 = {"supreme court", "mumbai"}
    u2 = {"supreme court", "narcotics control bureau"}
    ei = lambda k: math.log1p((corpus_n - entity_df.get(k, 0) + 0.5) / (entity_df.get(k, 0) + 0.5))
    expected_ent_rare = sum(ei(k) for k in (u1 & u2)) / max(1e-8, sum(ei(k) for k in (u1 | u2)))

    assert abs(row["rare_overlap"] - expected_rare) < 1e-9
    assert abs(row["bm25_proxy"] - 14.2) < 1e-9
    assert abs(row["bm25_self_ratio"] - (14.2 / 28.4)) < 1e-9
    assert abs(row["entity_rare_overlap"] - expected_ent_rare) < 1e-9
    assert list(row.keys()) == EXPECTED_COLUMNS

    probs = predict_proba(prod_rows, ranker)
    assert probs.shape == (1, 5)
    assert abs(float(probs.sum()) - 1.0) < 1e-4
