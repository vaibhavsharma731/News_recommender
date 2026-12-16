"""Phase 1 article discovery, dataset scoping, and filtered retrieval regressions."""
from datetime import datetime, timezone
import uuid

import pytest
from fastapi.testclient import TestClient

from api.server import app
from db.connection import SessionLocal, set_search_path
from db.dataset_repository import DatasetRepository
from db.models import Article, ArticleRecommendation
from db.repository import ArticleRepository


client = TestClient(app, raise_server_exceptions=True)


@pytest.fixture(scope="module")
def discovery_datasets():
    suffix = uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        cached = DatasetRepository.create_dataset(
            db, name=f"Discovery cached {suffix}", dataset_id=f"discovery_cached_{suffix}", pipeline_type="cached"
        )
        live = DatasetRepository.create_dataset(
            db, name=f"Discovery live {suffix}", dataset_id=f"discovery_live_{suffix}", pipeline_type="live"
        )
        set_search_path(db, cached["schema_name"])
        db.add_all([
            Article(id="c-a", title="Union budget market outlook", description="Budget analysis", section="business", subsection="Market", date=datetime(2024, 3, 1, tzinfo=timezone.utc)),
            Article(id="c-b", title="Bank credit report", description="Banking analysis", section="business", subsection="Banking", date=datetime(2024, 2, 1, tzinfo=timezone.utc)),
            Article(id="c-c", title="Election campaign", description="Politics report", section="india", subsection="Latest", date=datetime(2023, 5, 1, tzinfo=timezone.utc)),
            Article(id="c-d", title="Budget archive", description="Older budget analysis", section="business", subsection="Market", date=datetime(2023, 3, 1, tzinfo=timezone.utc)),
            Article(id="c-e", title="Budget same day", description="Budget analysis", section="business", subsection="Market", date=datetime(2024, 3, 1, tzinfo=timezone.utc)),
        ])
        db.commit()
        db.add_all([
            ArticleRecommendation(article_id="c-a", recommended_article_id="c-b", rank=1, score=.9),
            ArticleRecommendation(article_id="c-b", recommended_article_id="c-a", rank=1, score=.2),
        ])
        db.commit()

        set_search_path(db, live["schema_name"])
        db.add_all([
            Article(id="l-a", title="Quantum discovery laboratory", description="A filtered science report", section="technology", subsection="Science", date=datetime(2024, 6, 10, tzinfo=timezone.utc), embedding=[1.0] + [0.0] * 383),
            Article(id="l-b", title="Quantum gaming launch", description="A games report", section="technology", subsection="Gaming", date=datetime(2024, 6, 11, tzinfo=timezone.utc), embedding=[0.9, 0.1] + [0.0] * 382),
            Article(id="l-c", title="City weather", description="Local forecast", section="cities", subsection="Delhi", date=datetime(2022, 1, 1, tzinfo=timezone.utc), embedding=[0.0, 1.0] + [0.0] * 382),
        ])
        db.commit()
    yield cached, live
    with SessionLocal() as db:
        set_search_path(db, "public")
        DatasetRepository.delete_dataset(db, cached["id"])
        DatasetRepository.delete_dataset(db, live["id"])


def test_combined_filters_count_and_list_match(discovery_datasets):
    cached, _ = discovery_datasets
    response = client.get("/api/articles", params={
        "dataset": cached["id"], "section": "business", "subsection": "Market",
        "search": "budget", "date_from": "2024-01-01", "date_to": "2024-12-31",
        "sort": "oldest", "page": 1, "per_page": 20,
    })
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total"] == 2
    assert [row["id"] for row in data["articles"]] == ["c-a", "c-e"]


def test_deterministic_pagination_and_sorting(discovery_datasets):
    cached, _ = discovery_datasets
    common = {"dataset": cached["id"], "section": "business", "per_page": 2}
    newest_1 = client.get("/api/articles", params={**common, "sort": "newest", "page": 1}).json()
    newest_2 = client.get("/api/articles", params={**common, "sort": "newest", "page": 2}).json()
    ids = [row["id"] for row in newest_1["articles"] + newest_2["articles"]]
    assert ids == ["c-a", "c-e", "c-b", "c-d"]
    oldest = client.get("/api/articles", params={**common, "sort": "oldest", "page": 1}).json()
    assert [row["id"] for row in oldest["articles"]] == ["c-d", "c-b"]


def test_sections_are_scoped_to_resolved_dataset(discovery_datasets):
    cached, live = discovery_datasets
    cached_facets = client.get("/api/sections", params={"dataset": cached["id"]}).json()
    live_facets = client.get("/api/sections", params={"dataset": live["id"]}).json()
    assert cached_facets["sections"] == ["business", "india"]
    assert live_facets["sections"] == ["cities", "technology"]
    assert cached_facets["section_subsections"]["business"] == ["Banking", "Market"]
    assert live_facets["section_subsections"]["technology"] == ["Gaming", "Science"]


def test_live_confidence_sort_never_joins_missing_recommendation_table(discovery_datasets):
    _, live = discovery_datasets
    response = client.get("/api/articles", params={"dataset": live["id"], "sort": "confidence"})
    assert response.status_code == 200, response.text
    assert response.json()["total"] == 3


def test_anchor_id_respects_dataset_and_dates(discovery_datasets):
    cached, live = discovery_datasets
    params = dict(dataset=live["id"], article_id="l-a", date_from="2024-06-10", date_to="2024-06-10")
    data = client.get("/api/articles", params=params).json()
    assert data["total"] == 1 and data["articles"][0]["id"] == "l-a"
    assert client.get("/api/articles", params=dict(params, dataset=cached["id"])).json()["total"] == 0
    assert client.get("/api/articles", params=dict(params, article_id="l-b")).json()["total"] == 0


def test_invalid_date_range_is_rejected(discovery_datasets):
    cached, _ = discovery_datasets
    response = client.get("/api/articles", params={
        "dataset": cached["id"], "date_from": "2024-12-31", "date_to": "2024-01-01",
    })
    assert response.status_code == 400


def test_filtered_live_lexical_retrieval_applies_metadata_before_limit(discovery_datasets):
    _, live = discovery_datasets
    with SessionLocal() as db:
        set_search_path(db, live["schema_name"])
        rows = ArticleRepository.retrieve_hybrid_candidates(
            db, query_text="quantum", subsection="Science",
            date_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
            date_to=datetime(2025, 1, 1, tzinfo=timezone.utc), limit=10,
        )
    assert [row["id"] for row in rows] == ["l-a"]


def test_live_search_api_passes_combined_filters_to_retrieval(discovery_datasets):
    _, live = discovery_datasets
    response = client.post("/api/recommend", json={
        "dataset": live["id"], "query": "quantum", "method": "bm25", "top_k": 10,
        "section": "technology", "subsection": "Science",
        "date_from": "2024-01-01", "date_to": "2024-12-31", "result_sort": "oldest",
    })
    assert response.status_code == 200, response.text
    data = response.json()
    assert [row["article"]["id"] for row in data["recommendations"]] == ["l-a"]
    assert data["result_sort"] == "oldest"


def test_restrictive_filtered_vector_retrieval_stays_inside_filter(discovery_datasets):
    import numpy as np

    _, live = discovery_datasets
    with SessionLocal() as db:
        set_search_path(db, live["schema_name"])
        rows = ArticleRepository.retrieve_hybrid_candidates(
            db, embedding=np.asarray([1.0] + [0.0] * 383, dtype=np.float32),
            section="technology", subsection="Science",
            date_from=datetime(2024, 1, 1, tzinfo=timezone.utc),
            date_to=datetime(2025, 1, 1, tzinfo=timezone.utc), n_retrieve=10, limit=10,
        )
    assert [row["id"] for row in rows] == ["l-a"]
    assert rows[0]["vector_strategy"] == "exact"
    assert rows[0]["vector_pool_probe"] == 1
    assert rows[0]["vector_pool_probe_capped"] is False


def test_filtered_vector_retrieval_uses_hnsw_above_exact_cutoff(discovery_datasets, monkeypatch):
    import config
    import numpy as np

    _, live = discovery_datasets
    monkeypatch.setattr(config, "LIVE_EXACT_KNN_MAX_ROWS", 0)
    with SessionLocal() as db:
        set_search_path(db, live["schema_name"])
        rows = ArticleRepository.retrieve_hybrid_candidates(
            db, embedding=np.asarray([1.0] + [0.0] * 383, dtype=np.float32),
            section="technology", limit=10,
        )
    assert rows
    assert {row["vector_strategy"] for row in rows} == {"hnsw"}
    assert rows[0]["vector_pool_probe"] == 1
    assert rows[0]["vector_pool_probe_capped"] is True


def test_cached_in_memory_search_filters_before_candidate_ranking():
    import pandas as pd
    from src.recommender import Recommender

    rows = []
    for article_id, subsection, published in (
        ("keep", "Science", "2024-06-01"),
        ("wrong-subsection", "Gaming", "2024-06-02"),
        ("wrong-date", "Science", "2022-06-01"),
    ):
        rows.append({
            "id": article_id, "title": "Quantum research update", "description": "Quantum science",
            "body": "Quantum research and discovery.", "section": "technology", "subsection": subsection,
            "date": pd.Timestamp(published, tz="UTC"), "url": "", "image": "", "is_live": False,
            "pageViews": 0, "uniqueUsers": 0, "linked_ids": "[]", "created_at": None,
            "text_embed": "Quantum research update", "text_bm25": "quantum research science",
            "text_rerank": "Quantum research update. Quantum science.",
        })
    recommender = Recommender(pd.DataFrame(rows), use_neural=False)
    result = recommender.recommend(
        query="quantum", method="bm25", subsection="Science",
        date_from=datetime(2024, 1, 1).date(), date_to=datetime(2024, 12, 31).date(),
    )
    assert [row.article["id"] for row in result.recommendations] == ["keep"]
