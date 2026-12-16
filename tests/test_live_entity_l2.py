"""Old Live isolation from stored entity data and offline research regressions."""
import json
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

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


@pytest.mark.parametrize("setting", ["0", "1"])
def test_live_ignores_legacy_environment_switches(monkeypatch, setting):
    import runpy
    for name in ("NEWSREC_LIVE_ENTITY_EXTRACT", "NEWSREC_LIVE_ENTITY_RANK"):
        monkeypatch.setenv(name, setting)
    flags = runpy.run_path(config.__file__)
    assert not flags["LIVE_ENTITY_EXTRACTION_ENABLED"]
    assert not flags["LIVE_ENTITY_RANKING_ENABLED"]


def test_live_ignores_stored_entities_and_legacy_requests(entity_dataset, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Old Live accessed an inactive model or stored entity matches")

    for name in ("db.entities.bulk_get_entities", "src.entities.get_entity_extractor",
                 "src.experimental_ranker.get_ranker", "src.model_registry.get_embedder"):
        monkeypatch.setattr(name, forbidden)
    baseline = _request(entity_dataset, fresh_live_run=False).json()
    assert baseline["recommendations"]
    for requested in (True, False, None):
        response = _request(entity_dataset, fresh_live_run=False, use_entity_ranking=requested,
                            entity_strength=1, use_experimental_ranker=True).json()
        assert response["requested_settings"]["use_entity_ranking"] is requested
        assert response["timings"]["cache_hit"]
        assert response["effective_settings"]["entity_status"] == "disabled"
        assert response["entity_diagnostics"]["adjustments"] == 0
        assert response["recommendations"] == baseline["recommendations"]
    assert client.post("/api/db/entities/backfill", json={"dataset": entity_dataset}).status_code == 409


def test_specific_entities_must_match_by_label_and_cannot_demote_followups():
    from src.live_features import entity_adjustment
    generic = _entities(("location", "india"), ("date", "2024"), ("acronym", "abc"))
    source = generic + _entities(("person", "alpha"), ("company", "old"), ("product", "car"))
    wrong = generic + _entities(("organization", "alpha"))
    assert entity_adjustment(source, wrong)["multiplier"] == 1
    changed = _entities(("person", "alpha"), ("company", "new"), ("product", "train"))
    adjustment = entity_adjustment(source, changed)
    assert adjustment["shared"][0]["label"] == "person"
    assert adjustment["multiplier"] == 1
    assert not adjustment["applied"]


def test_entity_version_tracks_the_actual_model_config():
    version = config.entity_extraction_version
    model, revision = "urchade/gliner_small-v2.1", "4e091416cf7c3481db542c2a3d26156916f3a47f"
    assert version(model, revision, 0.5) == "gliner_small_v2_1_t0.5_v1"
    assert len({version(model, revision, 0.5), version(model, "other", 0.5),
                version("custom", revision, 0.5), version(model, revision, 0.5000001)}) == 4


def test_stale_pending_or_failed_entities_are_never_served(entity_dataset):
    from db.entities import bulk_get_entities
    with SessionLocal() as db:
        set_search_path(db, DatasetRepository.get_dataset_identity(db, entity_dataset)["schema_name"])
        db.execute(text("UPDATE article_entities SET extraction_version='old' WHERE article_id='source'"))
        set_article_entity_status(db, "same_2015", "pending")
        set_article_entity_status(db, "same_2026", "failed")
        set_article_entity_status(db, "weak", "ok", version="old")
        ids = ["source", "same_2015", "same_2026", "weak"]
        assert all(bulk_get_entities(db, ids).values())
        assert not any(bulk_get_entities(db, ids, current_only=True).values())
        assert "same_2015" in entity_backfill_candidates(db, version=config.ENTITY_EXTRACTION_VERSION)


def test_ingestion_invalidates_only_changed_model_inputs(entity_dataset):
    from api.editor_routes import _live_reusable_signals
    from db.entities import bulk_get_entities
    with SessionLocal() as db:
        set_search_path(db, DatasetRepository.get_dataset_identity(db, entity_dataset)["schema_name"])
        row = dict(db.execute(text(
            "SELECT id, title, description, body, text_embed FROM articles WHERE id='source'"
        )).mappings().one())
        assert _live_reusable_signals(db, [row]) == {"source"}
        changed = dict(row, body=(row["body"] or "") + " A witness appeared in court.")
        assert _live_reusable_signals(db, [changed]) == {"source"}
        assert not bulk_get_entities(db, ["source"])["source"]
        assert db.scalar(text("SELECT entity_extraction_status FROM articles WHERE id='source'")) is None
        db.rollback()
        assert _live_reusable_signals(db, [dict(row, text_embed="different")]) == set()
        assert db.scalar(text("SELECT embedding IS NULL FROM articles WHERE id='source'"))


@pytest.mark.parametrize("vector", [None, [0.1], [0.0] * 384, [float("nan")] * 384],
                         ids=["timeout", "bad_dimension", "zero", "nan"])
def test_manual_live_invalid_embedding_never_writes(entity_dataset, monkeypatch, vector):
    from api import editor_routes as editor
    from fastapi import HTTPException

    class Embedder:
        def encode(self, *args, **kwargs):
            if vector is None:
                raise TimeoutError
            return [vector]

    def clean(frame):
        return frame.assign(id="manual_test", date=editor.pd.Timestamp("2026-01-01", tz="UTC"),
                            text_embed="story", text_bm25="story", text_rerank="")

    monkeypatch.setattr(editor, "get_embedder", lambda **kwargs: Embedder())
    monkeypatch.setattr(editor, "clean_dataframe_live", clean)
    payload = editor.ManualLiveArticlePayload(title="Manual story", body="Article body", dataset=entity_dataset)
    with SessionLocal() as db:
        with pytest.raises(HTTPException) as failure:
            editor.add_manual_live_article(payload, db)
        assert failure.value.status_code == 503
        assert db.scalar(text("SELECT count(*) FROM articles WHERE id = 'manual_test'")) == 0


def test_manual_live_publishes_vector_without_gliner(entity_dataset, monkeypatch):
    from api import editor_routes as editor
    from db.entities import bulk_get_entities

    class Embedder:
        def encode(self, *args, **kwargs):
            return [_vec(.9)]

    def extractor(**kwargs):
        pytest.fail("Old Live attempted entity extraction")

    def clean(frame):
        return frame.assign(id="manual_test", date=editor.pd.Timestamp("2026-01-01", tz="UTC"),
                            text_embed="story", text_bm25="story", text_rerank="")

    monkeypatch.setattr(editor, "get_embedder", lambda **kwargs: Embedder())
    monkeypatch.setattr("src.entities.get_entity_extractor", extractor)
    monkeypatch.setattr(editor, "clean_dataframe_live", clean)
    payload = editor.ManualLiveArticlePayload(title="Manual story", body="Article body", dataset=entity_dataset)
    with SessionLocal() as db:
        result = editor.add_manual_live_article(payload, db)
        assert result["entity_status"] == "disabled"
    with SessionLocal() as db:
        set_search_path(db, DatasetRepository.get_dataset_identity(db, entity_dataset)["schema_name"])
        assert db.scalar(text("SELECT embedding IS NOT NULL FROM articles WHERE id='manual_test'"))
        assert not bulk_get_entities(db, ["manual_test"], current_only=True)["manual_test"]
        record = db.execute(text("""
            SELECT status, metadata_json, stage_timings FROM public.execution_records
            WHERE dataset_id = :dataset AND job_type = 'live_manual_ingestion'
        """), {"dataset": entity_dataset}).one()
        assert record.status == "completed"
        assert json.loads(record.metadata_json)["entity_status"] == "disabled"
        timings = json.loads(record.stage_timings)
        assert 0 <= timings["embed_ms"] <= timings["total_ms"]
        assert 0 <= timings["entity_ms"] <= timings["total_ms"]


def test_offline_bm25_distinguishes_missing_data_from_zero_matches(entity_dataset):
    from db.live_bm25 import ensure_live_bm25, score_live_pool
    with SessionLocal() as db:
        schema = DatasetRepository.get_dataset_identity(db, entity_dataset)["schema_name"]
        set_search_path(db, schema)
        ids = ["source", "weak", "same_2015"]
        assert score_live_pool(db, ids, "alpha")[1] == "missing_tables"
        ensure_live_bm25(db, schema)
        scores, status = score_live_pool(db, ids, "alpha")
        assert status == "active"
        assert scores["weak"] == 0 < scores["same_2015"]
        db.execute(text("DELETE FROM bm25_doc WHERE id='weak'"))
        assert score_live_pool(db, ids, "alpha")[1] == "incomplete_statistics"


def test_as_of_precedes_each_branch_limit(entity_dataset):
    from datetime import datetime, timezone
    with SessionLocal() as db:
        set_search_path(db, DatasetRepository.get_dataset_identity(db, entity_dataset)["schema_name"])
        db.execute(text("""INSERT INTO article_links (source_article_id,target_article_id)
                           VALUES ('source','same_2026'), ('source','same_2015')"""))
        source = ArticleRepository.get_article(db, "source")
        rows = ArticleRepository.retrieve_live_story_candidates(
            db, source_id="source", embedding=source.embedding, story_terms=["alpha"],
            story_identifiers=source.story_identifiers, focus_lexical=True, branch_limit=1,
            as_of=datetime(2016, 1, 1, tzinfo=timezone.utc))
        assert [r["id"] for r in rows] == ["same_2015"]
        assert set(rows[0]["branches"]) == {"dense", "distinctive_lexical", "story_identifier", "editorial_link"}


def test_retired_options_are_ignored_and_absent_from_live_results(entity_dataset):
    from api.recommendations.contracts import RecommendRequest
    old_options = {"use_experimental_ranker": True, "experimental_influence": 0.3,
                   "experimental_shadow": False}
    assert old_options.keys().isdisjoint(RecommendRequest.model_json_schema()["properties"])
    baseline = _request(entity_dataset).json()
    result = _request(entity_dataset, **old_options).json()
    assert result["recommendations"] == baseline["recommendations"]
    assert result["recommendations"]
    encoded = json.dumps(result)
    for name in (*old_options, "experimental_ranker", "l2_", '"l2"', "bm25_raw",
                 "bm25_enabled", "bm25_status", "candidate_bm25"):
        assert name not in encoded
    raw = _request(entity_dataset, calibrate=False).json()
    assert _ids(raw) == _ids(result)
    assert [r["boosted_score"] for r in raw["recommendations"]] == [
        r["boosted_score"] for r in result["recommendations"]]
    assert all(r["confidence_band"] == "RAW" for r in raw["recommendations"])


def test_forced_backfill_reaches_later_pages(entity_dataset):
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, entity_dataset)
        set_search_path(db, ds["schema_name"])
        args = dict(version=config.ENTITY_EXTRACTION_VERSION, limit=2, force=True)
        first = entity_backfill_candidates(db, **args)
        second = entity_backfill_candidates(db, after_id=first[-1], **args)
        assert len(first) == len(second) == 2
        assert not set(first).intersection(second)
        assert not entity_backfill_candidates(db, after_id=second[-1], **args)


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


def test_offline_feature_parity_against_research_definitions():
    import math
    from datetime import datetime, timezone

    pytest.importorskip("xgboost")
    from src.experimental_ranker import (
        EXPECTED_COLUMNS, build_feature_rows, get_ranker, predict_proba, reset_ranker, tokens,
    )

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
