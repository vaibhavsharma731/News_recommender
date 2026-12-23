import json
import uuid
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.server import app, invalidate_dataset_runtime
from db.connection import SessionLocal, ensure_live_story_search, set_search_path
from db.dataset_repository import DatasetRepository
from db.repository import ArticleRepository


client = TestClient(app)


def test_live_replay_preserves_unjudged_results_and_direct_denominator(tmp_path):
    from research.event_entity.evaluate_live import judgments, summarize
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("source,candidate,relationship\ns,a,development\nt,b,unrelated\n")
    labels = judgments(pairs)
    response = {
        "recommendations": [{"article": {"id": "unknown"}}, {"article": {"id": "a"}}],
        "retrieval_diagnostics": {"candidate_ids": ["unknown", "a"], "eligible_ids": ["unknown", "a"]},
        "entity_diagnostics": {"status": "disabled"},
    }
    stats = summarize([(labels["s"], response, 4), (labels["t"], dict(response, recommendations=[]), 8)])
    assert stats["sources_with_direct"] == stats["empty"] == stats["top5_direct"] == 1
    assert stats["direct_mrr_at_5"] == 0.5
    assert stats["top5_unjudged"] == 1 and stats["top5_unrelated"] == 0
    pairs.write_text(pairs.read_text() + "s,a,unrelated\n")
    with pytest.raises(ValueError, match="duplicate"):
        judgments(pairs)


def _vec(cosine=None):
    if cosine is None:
        return None
    v = np.zeros(384, dtype=np.float32)
    v[0] = cosine
    v[1] = max(0.0, 1.0 - cosine * cosine) ** 0.5
    return v.tolist()


def _row(aid, title, desc, date, cosine, linked=None, section="india"):
    return {
        "id": aid, "title": title, "description": desc, "body": desc,
        "section": section, "subsection": "", "date": date, "url": "", "image": "",
        "is_live": False, "premium": False, "page_views": 10, "unique_users": 5,
        "linked_ids": json.dumps(linked or []), "text_embed": f"{title}. {desc}",
        "text_bm25": f"{title}. {desc}", "text_rerank": "", "embedding": _vec(cosine),
        "embed_token_count": 0, "rerank_token_count": 0, "is_truncated": False,
        "recipe_version": "fixture",
    }


@pytest.fixture
def live_dataset():
    dataset_id = f"live_story_{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        ds = DatasetRepository.create_dataset(db, "Live Story Fixture", dataset_id=dataset_id, pipeline_type="live")
        set_search_path(db, ds["schema_name"])
        rows = [
            _row("source", "Person Alpha booked in Mumbai narcotics Case No 42/2014", "Court opens proceedings", "2014-05-01", 1.0),
            _row("same_2026", "Court acquits Person Alpha in Case No 42/2014", "Final ruling in the Mumbai proceeding", "2026-01-10", .83),
            _row("same_2015", "Chargesheet filed in Case No 42/2014", "Person Alpha faces next stage in court", "2015-02-01", .78),
            _row("generic_2026", "Mumbai reports rise in narcotics cases", "General enforcement report", "2026-02-01", .96),
            _row("other_case", "Person Alpha arrested in separate narcotics Case No 91/2026", "A different Mumbai proceeding", "2026-03-01", .94),
            _row("politics", "Mumbai coalition prepares for civic vote", "Unrelated city politics", "2026-03-02", .91),
            _row("future", "Court update in Case No 42/2014", "Not yet published", "2027-01-01", .88),
        ]
        ArticleRepository.bulk_upsert_articles_fast(db, rows)
    invalidate_dataset_runtime(dataset_id)
    yield dataset_id
    with SessionLocal() as db:
        DatasetRepository.delete_dataset(db, dataset_id)
    invalidate_dataset_runtime(dataset_id)


def test_cached_budget_search_without_models(monkeypatch):
    dataset = "budget_" + uuid.uuid4().hex[:8]
    monkeypatch.setattr("api.server.get_recommender", lambda *_: pytest.fail("loaded recommender"))
    monkeypatch.setattr("api.server.require_models", lambda: pytest.fail("required models"))
    with SessionLocal() as db:
        ds = DatasetRepository.create_dataset(db, "Budget fixture", dataset_id=dataset)
    try:
        with SessionLocal() as db:
            set_search_path(db, ds["schema_name"])
            ArticleRepository.bulk_upsert_articles_fast(db, [
                _row(str(i), f"Union Budget {i}", "Finance coverage", "2025-02-01", None)
                for i in range(10)
            ])
        for method in ("tfidf", "bm25"):
            response = client.post("/api/recommend", json=dict(
                dataset=dataset, query="Union Budget", method=method, top_k=10, diversify=False))
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["source"] == "cached"
            assert data["effective_method"] == "bm25"
            assert len(data["recommendations"]) == 10
    finally:
        with SessionLocal() as db:
            DatasetRepository.delete_dataset(db, dataset)
        invalidate_dataset_runtime(dataset)


def test_fresh_hybrid_batches_dense_settings(live_dataset):
    from sqlalchemy import event
    from db.connection import engine

    statements = []

    def record(conn, cursor, statement, params, context, many):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        response = client.post("/api/recommend", json=dict(
            dataset=live_dataset, article_id="source", fresh_live_run=True, retrieval_mode="hybrid"))
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert response.status_code == 200, response.text
    dense = [s for s in statements if "hnsw." in s]
    assert len(dense) == 1 and "ORDER BY embedding <=>" in dense[0]
    assert response.json()["recommendations"]


def _request(dataset, method="hybrid"):
    return client.post("/api/recommend", json={
        "article_id": "source", "dataset": dataset, "method": method,
        "top_k": 5, "diversify": True, "calibrate": True,
        "as_of": "2026-11-22T00:00:00Z",
    })


def test_story_order_and_weak_rejection_through_http(live_dataset):
    response = _request(live_dataset)
    assert response.status_code == 200, response.text
    data = response.json()
    ids = [r["article"]["id"] for r in data["recommendations"]]
    assert ids == ["same_2026", "same_2015"]
    assert data["method"] == "live_story_hybrid"
    assert data["algorithm"] == "v2"
    assert data["timings"]["candidate_count"] >= 5
    assert data["timings"]["eligible_count"] == 2
    assert {"same_2026", "same_2015"}.issubset(data["retrieval_diagnostics"]["candidate_ids"])
    assert all(json.loads(r["reason"])["qualification"] == "direct_development" for r in data["recommendations"])
    for rec in data["recommendations"]:
        assert "person alpha" in rec["evidence"]["shared_story_terms"]
        assert rec["evidence"]["focused_query_run"] is True
    small = client.post("/api/recommend", json={"article_id": "source", "dataset": live_dataset,
                        "method": "hybrid", "top_k": 1, "as_of": "2026-11-22T00:00:00Z"}).json()
    assert "same_2015" in small["retrieval_diagnostics"]["candidate_ids"]


def test_legacy_live_request_invokes_zero_models(live_dataset, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("live article request attempted model inference")
    monkeypatch.setattr("src.reranker.Reranker", forbidden)
    monkeypatch.setattr("src.model_registry.get_embedder", forbidden)
    response = _request(live_dataset, method="hybrid+rerank")
    assert response.status_code == 200, response.text
    assert response.json()["effective_method"] == "live_story_hybrid"
    assert response.json()["timings"].get("rerank_ms", 0) == 0


def test_live_uses_postgres_even_with_legacy_statistics(live_dataset, monkeypatch):
    from db.live_bm25 import ensure_live_bm25

    monkeypatch.setenv("NEWSREC_LIVE_BM25", "1")
    with SessionLocal() as db:
        schema = DatasetRepository.get_dataset(db, live_dataset)["schema_name"]
        set_search_path(db, schema)
        ensure_live_bm25(db, schema)
        diagnostics = {}
        rows = ArticleRepository.retrieve_live_story_candidates(
            db, story_terms=["mumbai"], focus_lexical=True, diagnostics=diagnostics)
        assert rows and diagnostics["lexical_method"] == "ts_rank_cd"
        assert all(r["lexical_method"] == "ts_rank_cd" for r in rows)
        assert all("bm25_raw" not in r and "self_bm25" not in r for r in rows)


def test_live_lab_measures_each_run_and_skips_disabled_work(live_dataset, monkeypatch):
    body = {"article_id": "source", "dataset": live_dataset, "fresh_live_run": True,
            "as_of": "2026-11-22T00:00:00Z"}
    for _ in range(2):
        response = client.post("/api/recommend", json=body)
        assert response.status_code == 200
        timings = response.json()["timings"]
        stages = timings["stages_ms"]
        assert {"source_lookup", "dense", "lexical", "identifiers", "editorial_links",
                "eligibility", "metadata_boosts", "mmr", "calibration"} <= stages.keys()
        assert timings["total_ms"] == pytest.approx(sum(stages.values()), abs=0.02)

    def forbidden(*args, **kwargs):
        pytest.fail("A disabled stage ran")

    monkeypatch.setattr("api.recommendations.live_story.ConfidenceCalibrator", forbidden)
    monkeypatch.setattr("api.recommendations.live_story.mmr", forbidden)
    response = client.post("/api/recommend", json={**body, "use_boosts": False,
                                                    "diversify": False, "calibrate": False})
    assert response.status_code == 200
    data = response.json()
    assert {"metadata_boosts", "mmr", "calibration"}.isdisjoint(data["timings"]["stages_ms"])
    assert all(r["confidence_band"] == "RAW" for r in data["recommendations"])
    assert client.post("/api/recommend", json={**body, "dataset": "default"}).status_code == 400


def test_reader_year_title_and_random_sample_share_dataset(live_dataset):
    params = {"dataset": live_dataset, "year": 2026, "title": "MUMBAI"}
    for sort in ("date", "random"):
        data = client.get("/api/articles", params={**params, "sort": sort}).json()
        assert data["total"] == 2
        assert {a["id"] for a in data["articles"]} == {"politics", "generic_2026"}
    assert client.get("/api/articles", params={**params, "title": "%"}).json()["total"] == 0
    missing = {"dataset": live_dataset + "_missing"}
    assert client.get("/api/articles", params=missing).status_code == 404
    assert client.get("/api/articles/years", params=missing).status_code == 404


def test_reverse_link_across_uploads_and_cache_invalidation(live_dataset):
    first = _request(live_dataset).json()
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        ArticleRepository.bulk_upsert_articles_fast(db, [
            _row("linked_update", "High Court closes proceedings involving Person Alpha",
                 "Later report links the original coverage", "2026-06-01", .55, linked=["source"], section="legal")
        ])
    invalidate_dataset_runtime(live_dataset)
    second = _request(live_dataset).json()
    ids = [r["article"]["id"] for r in second["recommendations"]]
    assert "linked_update" in ids
    linked = next(r for r in second["recommendations"] if r["article"]["id"] == "linked_update")
    assert "editorial_link" in linked["evidence"]["retrieval_branches"]
    assert first != second


def test_missing_embedding_can_qualify_by_identifier(live_dataset):
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        ArticleRepository.bulk_upsert_articles_fast(db, [
            _row("no_embedding", "Appeal filed in Case No 42/2014", "Another court milestone", "2016-01-01", None)
        ])
    invalidate_dataset_runtime(live_dataset)
    ids = [r["article"]["id"] for r in _request(live_dataset).json()["recommendations"]]
    assert "no_embedding" in ids


def test_noncrime_conflicting_elections_are_rejected():
    dataset_id = f"live_election_{uuid.uuid4().hex[:8]}"
    try:
        with SessionLocal() as db:
            ds = DatasetRepository.create_dataset(db, "Election Fixture", dataset_id=dataset_id, pipeline_type="live")
            set_search_path(db, ds["schema_name"])
            ArticleRepository.bulk_upsert_articles_fast(db, [
                _row("source", "Leader Beta contests North seat in 2020 election", "Campaign begins", "2020-01-01", 1.0),
                _row("same_poll", "Leader Beta wins North seat in 2020 election", "Result declared", "2020-03-01", .85),
                _row("weak_poll", "Leader Beta contests North seat in 2020 election", "Campaign opens", "2020-03-02", .75),
                _row("other_poll", "Leader Beta contests South seat in 2024 election", "Different election", "2024-03-01", .95),
            ])
        invalidate_dataset_runtime(dataset_id)
        ids = [r["article"]["id"] for r in _request(dataset_id).json()["recommendations"]]
        assert "same_poll" in ids
        assert "weak_poll" not in ids
        assert "other_poll" not in ids
    finally:
        with SessionLocal() as db:
            try:
                DatasetRepository.delete_dataset(db, dataset_id)
            except Exception:
                db.rollback()


def test_broad_topics_require_independent_subjects():
    from api.recommendations.live_story import _eligible_candidates
    from src.story_signals import independent_story_terms
    name = {"rupert murdoch", "rupert", "murdoch", "2024"}
    assert independent_story_terms(name, name) == ["rupert murdoch"]
    source = {"story_identifiers": [], "story_election_years": [], "story_terms_list": list(name)}
    candidate = {"id": "other", "story_terms_list": list(name), "dense_score": .75, "rrf_score": .03}
    assert not _eligible_candidates([candidate], source, "source", name, None, False, 5)[0]
    candidate["story_terms_list"].append("chairman")
    assert _eligible_candidates([candidate], source, "source", name | {"chairman"}, None, False, 5)[0]


def test_all_weak_pool_returns_zero():
    dataset_id = f"live_weak_{uuid.uuid4().hex[:8]}"
    try:
        with SessionLocal() as db:
            ds = DatasetRepository.create_dataset(db, "Weak Fixture", dataset_id=dataset_id, pipeline_type="live")
            set_search_path(db, ds["schema_name"])
            ArticleRepository.bulk_upsert_articles_fast(db, [
                _row("source", "Harbour authority publishes shipping schedule", "Port timetable", "2020-01-01", 1.0),
                _row("weak", "City council debates school budget", "Unrelated meeting", "2026-01-01", .94),
            ])
        invalidate_dataset_runtime(dataset_id)
        data = _request(dataset_id).json()
        assert data["recommendations"] == []
        assert [item["id"] for item in data["fallback"]["items"]] == ["weak"]
        assert data["low_confidence"] is True
    finally:
        with SessionLocal() as db:
            try:
                DatasetRepository.delete_dataset(db, dataset_id)
            except Exception:
                db.rollback()


def test_feature_matches_require_topic_not_just_person_name():
    from src.story_signals import extract_story_signals, classify_story_match

    def article(title):
        signals = extract_story_signals(title)
        return {"title": title, "story_terms_list": signals["terms"],
                "story_events": signals["events"]}

    source = article("Mukesh Ambani lavish properties and real estate holdings")
    related = article("Mukesh Ambani properties: luxurious real estate holdings")
    unrelated = article("Mukesh Ambani attends daughter's wedding celebrations")
    assert classify_story_match(source, related, .90, .3)["eligible"]
    assert not classify_story_match(source, unrelated, .90, .3)["eligible"]
    assert not classify_story_match(source, related, .50, .3)["eligible"]


def test_event_label_cannot_block_a_subject_match():
    from src.story_signals import extract_story_signals, classify_story_match

    title = "The Metaverse: A brave new world for industry"
    summary = "Technology changes occur both rapidly and subtly"
    signals = extract_story_signals(title, summary, "Businesses search for new applications.")
    source = {"title": title, "description": summary, "story_events": signals["events"],
              "story_terms_list": signals["terms"]}
    candidate = {"title": "How metaverse technology is changing retail"}
    assert source["story_events"] == ["investigation"]
    assert classify_story_match(source, candidate, .84, 0)["class"] == "related_feature"
    source["title"] = "Investigation into metaverse technology firms"
    assert classify_story_match(source, candidate, .84, 0)["class"] == "related_feature"


def test_office_tag_cannot_qualify_unrelated_winners_lists():
    from src.story_signals import classify_story_match

    common = {"story_terms_list": ["2024", "winners", "list", "winners list"],
              "story_events": ["office"]}
    source = {**common, "title": "Independence Day Gallantry Awards 2024: Full List of Winners"}
    candidate = {**common, "title": "Sikkim Assembly Election 2024 Winners List",
                 "story_events": ["office", "election"], "story_election_years": ["2024"]}
    assert not classify_story_match(source, candidate, .653, .1)["eligible"]


def test_lexical_candidate_gets_exact_cosine_without_dense_branch_vote(live_dataset):
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        # The highest dense result is the unrelated generic story. The matching
        # case must still receive its real cosine when another branch finds it.
        rows = ArticleRepository.retrieve_live_story_candidates(
            db, embedding=_vec(1.0), story_terms=["chargesheet"], source_id="source",
            branch_limit=1, final_limit=10)
        candidate = next(r for r in rows if r["id"] == "same_2015")
        assert candidate["dense_score"] == pytest.approx(.78, abs=1e-6)
        assert "dense" not in candidate["branches"]


def test_live_results_display_selected_set_in_score_order(live_dataset):
    data = _request(live_dataset).json()
    scores = [r["boosted_score"] for r in data["recommendations"]]
    assert scores == sorted(scores, reverse=True)


def test_dense_candidate_gets_topic_score_without_incidental_phrase(live_dataset):
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        db.execute(text("UPDATE articles SET story_terms_text = 'river flood' WHERE id='generic_2026'"))
        db.execute(text("UPDATE articles SET story_terms_text = 'river flood river flood river flood' "
                        "WHERE id='same_2015'"))
        rows = ArticleRepository.retrieve_live_story_candidates(
            db, embedding=_vec(1.0), source_id="source", story_terms=["summer festival", "river", "flood"],
            focus_lexical=True, branch_limit=1)
        by_id = {r["id"]: r for r in rows}
        assert "distinctive_lexical" in by_id["same_2015"]["branches"]
        assert by_id["generic_2026"]["branches"] == ["dense"]
        assert by_id["generic_2026"]["lexical_score"] > 0


def test_live_uses_canonical_section_and_recency_boosts(live_dataset):
    import config
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        db.execute(text("UPDATE articles SET section='INDIA_NEWS' WHERE id='source'"))
        db.commit()
    invalidate_dataset_runtime(live_dataset)
    data = _request(live_dataset).json()
    for result in data["recommendations"]:
        parts = result["evidence"]["domain_boosts"]
        assert parts["section"] == config.SECTION_BOOST_UMBRELLA
        if result["article"]["id"] == "same_2026":
            assert parts["recency"] == config.RECENCY_MAX_BOOST_MULT
        else:
            assert 1 < parts["recency"] < config.RECENCY_MAX_BOOST_MULT
        assert set(parts) == {"section", "subsection", "editorial", "popularity", "recency", "domain_multiplier"}
        assert "rerank_score" not in result
        assert not {"query_embed_ms", "dense_scan_ms", "rerank_ms"}.intersection(data["timings"])
        assert result["evidence"]["taxonomy"]["canonical"] == "india"
        assert result["evidence"]["taxonomy_version"] == config.taxonomy_fingerprint()


def test_story_backfill_is_resumable(live_dataset):
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        db.execute(text("UPDATE articles SET story_terms_text=NULL WHERE id='same_2015'"))
        db.commit()
        assert ArticleRepository.backfill_story_metadata(db, batch_size=1) == 1
        while ArticleRepository.backfill_story_metadata(db, batch_size=100):
            pass
        assert ArticleRepository.backfill_story_metadata(db, batch_size=100) == 0


def test_compact_lexical_index_migration_and_writes():
    schema = "test_story_search_" + uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        # All DDL and data roll back at the end. Use qualified writes as cloning does.
        db.execute(text(f"CREATE SCHEMA {schema}"))
        db.execute(text(f"""CREATE TABLE {schema}.articles (
            id text PRIMARY KEY, section text, date timestamptz, story_terms_text text)"""))
        db.execute(text(f"""INSERT INTO {schema}.articles VALUES
            ('a', 'sport', '2020-01-01', 'world cup final final'), ('b', NULL, NULL, NULL)"""))
        ensure_live_story_search(db, schema)
        ensure_live_story_search(db, schema)

        def assert_matches_archive():
            missing = db.execute(text(f"""
                SELECT count(*) FROM {schema}.article_story_search s
                FULL JOIN {schema}.articles a USING (id)
                WHERE a.id IS NULL OR s.id IS NULL OR
                      (s.section, s.date, s.document) IS DISTINCT FROM
                      (a.section, a.date, to_tsvector('simple', coalesce(a.story_terms_text, '')))
            """)).scalar()
            assert missing == 0

        assert_matches_archive()
        db.execute(text(f"""UPDATE {schema}.articles SET id='c', section='news',
                          date='2021-02-01', story_terms_text='final results' WHERE id='a'"""))
        db.execute(text(f"DELETE FROM {schema}.articles WHERE id='b'"))
        db.execute(text(f"INSERT INTO {schema}.articles (id, story_terms_text) VALUES ('d','world cup')"))
        assert_matches_archive()
        with db.begin_nested() as savepoint:
            db.execute(text(f"TRUNCATE {schema}.articles"))
            assert db.execute(text(f"SELECT count(*) FROM {schema}.article_story_search")).scalar() == 0
            savepoint.rollback()
        assert_matches_archive()


def test_focused_lexical_results_equal_native_rank_for_every_match(live_dataset):
    """Compare with the original, unfactored tsquery, including inactive-arm positions."""
    import random
    from itertools import combinations
    from db.repository import live_lexical_query
    from src.story_signals import focused_story_query

    topics = ["appeal", "election", "audit", "count", "report", "ballot"]
    original = "((city <-> court | high <-> court) & (" + " | ".join(topics) + "))"
    original += "".join(f" | ({a} & {b})" for a, b in combinations(topics, 2))
    query, arms = focused_story_query(["city court", "high court", *topics])
    # 'city' inside a topic cover contributes a position even without the
    # complete phrase. Distractors and repeated terms exercise cover gaps.
    docs = ["appeal city election", "appeal unrelated election", "high court appeal",
            "court high ballot", "city court court appeal", "appeal appeal",
            "appeal election", "appeal election", "appeal count ballot report audit"]
    rng = random.Random(41)
    words = topics + ["high", "city", "court", "unrelated"]
    docs.extend(" ".join(rng.choices(words, k=rng.randint(2, 40))) for _ in range(200))
    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        db.execute(text("""INSERT INTO article_story_search (id,section,date,document)
                        VALUES (:id,'fixture','2020-01-01',to_tsvector('simple',:doc))"""),
                   [{"id": f"rank-{i}", "doc": doc} for i, doc in enumerate(docs)])
        sql, params = live_lexical_query(db, query, rank_arms=arms)
        for limit in (10, 500):
            expected = db.execute(text("""
                SELECT id, ts_rank_cd(document,to_tsquery('simple',:q)) AS score
                FROM article_story_search WHERE document @@ to_tsquery('simple',:q) AND section='fixture'
                ORDER BY score DESC,date DESC NULLS LAST,id LIMIT :limit
            """), {"q": original, "limit": limit}).all()
            actual = db.execute(text(sql), {**params, "section": "fixture", "exclude": None,
                                            "limit": limit}).all()
            assert actual == expected


@pytest.mark.parametrize("terms", [
    ["court", "alpha", "court"], ["court opens", "alpha", "court"],
    ["case no", "alpha faces", "final ruling"], ["court opens", "mumbai", "absent"],
])
def test_compact_lexical_scores_match_postgres(live_dataset, terms):
    from src.story_signals import lexical_tsquery

    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        db.execute(text("""
            UPDATE articles SET story_terms_text = 'court alpha court opens alpha court'
            WHERE id IN ('same_2026','same_2015')
        """))
        expected = db.execute(text("""
            SELECT id, ts_rank_cd(to_tsvector('simple', coalesce(story_terms_text,'')),
                                  to_tsquery('simple', :q)) AS score
            FROM articles WHERE id <> 'source' AND section = 'india'
                AND to_tsvector('simple', coalesce(story_terms_text,'')) @@ to_tsquery('simple', :q)
            ORDER BY score DESC, date DESC NULLS LAST, id LIMIT 4
        """), {"q": lexical_tsquery(terms)}).all()
        rows = ArticleRepository.retrieve_live_story_candidates(
            db, story_terms=terms, source_id="source", section="india", branch_limit=4)
        assert [(r["id"], r["lexical_score"]) for r in rows] == list(expected)


def test_signal_extraction_handles_acronyms_idf_and_clean_phrases():
    from src.story_signals import STORY_SIGNAL_VERSION, extract_story_signals, focused_story_query

    signals = extract_story_signals(
        "RBI and SEBI tighten AI norms in Vikrant Massey's new EV venture. In Mumbai",
        "New rules apply to EV startups and AI lending.",
        idf_lookup={"rbi": 5.2, "sebi": 5.0, "startups": 2.1, "rules": 1.1},
        corpus_n=1000,
    )
    assert signals["signal_version"] == STORY_SIGNAL_VERSION
    assert "rbi" in signals["terms"]
    assert "sebi" in signals["terms"]
    assert "ai" in signals["terms"]
    assert "ev" in signals["terms"]
    assert all("'" not in p and "." not in p for p in signals["terms"])
    assert "vikrant massey" in signals["terms"]

    lex_q, _ = focused_story_query(
        ["vikrant massey's", "new smartphone essentials. the", "battery", "smartphone"],
        include_phrase_words=True,
    )
    assert "'s'" not in lex_q
    assert "vikrant" in lex_q and "massey" in lex_q
    assert "battery" in lex_q


def test_lexical_only_mode_and_diagnostics_return_relevant_stories(live_dataset):
    resp = client.post("/api/recommend", json={
        "article_id": "source",
        "dataset": live_dataset,
        "candidate_strategy": "lexical_only",
        "top_k": 5,
        "fresh_live_run": True,
        "as_of": "2026-11-22T00:00:00Z",
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    ids = [r["article"]["id"] for r in data["recommendations"]]
    assert "same_2026" in ids
    assert "same_2015" in ids
    assert "politics" not in ids
    diag = data["retrieval_diagnostics"]
    assert diag["gin_hit_count"] >= 2
    assert diag["lexical_only_candidate_count"] >= 2
    assert isinstance(diag["eligibility_rejections"], dict)
    for rec in data["recommendations"]:
        sb = rec["evidence"]["score_breakdown"]
        assert sb["lexical_normalized"] > 0.0
        assert sb["lexical_contribution"] > 0.0


def test_versioned_backfill_updates_stale_rows_without_touching_embeddings(live_dataset):
    from src.story_signals import STORY_SIGNAL_VERSION

    with SessionLocal() as db:
        ds = DatasetRepository.get_dataset(db, live_dataset)
        set_search_path(db, ds["schema_name"])
        before_emb = db.scalar(text("SELECT embedding::text FROM articles WHERE id='source'"))
        db.execute(text("UPDATE articles SET story_signal_version = 'v1_old' WHERE id='source'"))
        db.commit()
        updated = ArticleRepository.backfill_story_metadata(db, batch_size=10)
        assert updated == 1
        assert ArticleRepository.backfill_story_metadata(db, batch_size=10) == 0
        row = db.execute(text("SELECT story_signal_version, embedding::text FROM articles WHERE id='source'")).one()
        assert row[0] == STORY_SIGNAL_VERSION
        assert row[1] == before_emb
