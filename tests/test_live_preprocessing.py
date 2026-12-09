"""
tests/test_live_preprocessing.py — Test suite for Pipeline B (Live Preprocessing)

Verifies:
1. POST /api/db/preprocess-live generates dense embeddings for articles.
2. Cross-Encoder reranking and recommendations precomputation are bypassed (rec count remains 0).
3. Telemetry (ExecutionRecord) is recorded for live preprocessing.
4. Live Recommender can serve recommendations from the preprocessed dataset.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.server import app
from db.connection import SessionLocal, set_search_path
from db.dataset_repository import DatasetRepository
from db.models import Article


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def clone_source():
    with SessionLocal() as db:
        ds = DatasetRepository.create_dataset(db, name="Preprocessing fixture")
        try:
            set_search_path(db, ds["schema_name"])
            db.add_all([Article(id=str(i), title=f"Railway station development {i}",
                                text_embed=f"Railway station development {i}") for i in range(5)])
            db.commit()
            yield ds["id"]
        finally:
            set_search_path(db, "public")
            DatasetRepository.delete_dataset(db, ds["id"])


def test_live_preprocessing_pipeline_b(client, models_on, clone_source):
    test_ds_id = "test_live_prep_suite"
    with SessionLocal() as db:
        # Clean up any leftover from previous runs
        try:
            DatasetRepository.delete_dataset(db, test_ds_id)
        except ValueError:
            pass
        
        # 1. Create isolated test dataset
        ds = DatasetRepository.create_dataset(
            db,
            dataset_id=test_ds_id,
            name="Live Preprocessing Test Dataset",
            pipeline_type="live",
            description="Testing Pipeline B fast embedding generation",
        )
        assert ds["id"] == test_ds_id
        schema = ds["schema_name"]

        # 2. Clone 5 articles from default into this schema WITHOUT embeddings
        cloned = DatasetRepository.clone_articles(db, clone_source, test_ds_id, with_embeddings=False, limit=5)
        assert cloned == 5

        # Check that embeddings are indeed NULL
        count_null = db.execute(text(f"SELECT count(*) FROM {schema}.articles WHERE embedding IS NULL;")).scalar()
        assert count_null == cloned

    # 4. Trigger Live Preprocessing API
    resp = client.post(
        "/api/db/preprocess-live",
        json={"dataset": test_ds_id, "batch_size": 64, "recompute_all": False},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "processing"
    assert data["dataset"] == test_ds_id
    job_id = data["job_id"]

    # Poll until completed (remote URL fallback + local model load can take up to 25s)
    import time
    completed = False
    for _ in range(120):
        time.sleep(0.5)
        j_resp = client.get(f"/api/db/jobs/{job_id}?dataset={test_ds_id}")
        if j_resp.status_code == 200:
            j_data = j_resp.json()
            if j_data.get("status") == "completed":
                completed = True
                break
            elif j_data.get("status") == "failed":
                pytest.fail(f"Job failed: {j_data.get('error')}")

    assert completed, "Live preprocessing job did not complete in time"

    # 5. Verify database state
    with SessionLocal() as db:
        # All articles should now have non-null embeddings
        still_null = db.execute(text(f"SELECT count(*) FROM {schema}.articles WHERE embedding IS NULL;")).scalar()
        assert still_null == 0

        # Recommendation pairs MUST remain 0 because Pipeline B does not precompute recs
        recs_table = db.execute(text("SELECT to_regclass(:name)"), {"name": f"{schema}.article_recommendations"}).scalar()
        assert recs_table is None

        # 6. Verify ExecutionRecord was recorded
        exec_record = db.execute(
            text(
                "SELECT job_type, dataset_id, status, articles_success "
                "FROM execution_records WHERE dataset_id = :ds ORDER BY created_at DESC LIMIT 1;"
            ),
            {"ds": test_ds_id},
        ).fetchone()
        assert exec_record is not None
        assert exec_record[0] == "live_preprocessing"
        assert exec_record[1] == test_ds_id
        assert exec_record[2] == "completed"
        assert exec_record[3] == cloned

        # 7. Clean up
        DatasetRepository.delete_dataset(db, test_ds_id)

def test_live_preprocessing_backfills_entities_without_reembedding(monkeypatch):
    from uuid import uuid4
    from unittest.mock import Mock
    import config
    from api import editor_routes
    from db.repository import ArticleRepository
    from src import entities

    dataset_id = f"test_entity_prep_{uuid4().hex[:12]}"
    extractor = Mock()
    extractor.extract.side_effect = [
        RuntimeError("worker offline"),
        [[{"entity_key": "delhi", "surface": "Delhi", "label": "location", "score": 0.9}]],
    ]
    monkeypatch.setattr(config, "LIVE_ENTITY_EXTRACTION_ENABLED", True)
    monkeypatch.setattr(entities, "get_entity_extractor", lambda **kwargs: extractor)
    monkeypatch.setattr(editor_routes, "get_embedder", lambda **kwargs: pytest.fail("Unexpected embedding call"))
    monkeypatch.setattr(editor_routes, "_reload_live_engine", lambda **kwargs: None)

    with SessionLocal() as db:
        ds = DatasetRepository.create_dataset(db, dataset_id=dataset_id, name="Entity preprocessing test", pipeline_type="live")
        schema = ds["schema_name"]
        try:
            set_search_path(db, schema)
            db.add(Article(id="example", title="Delhi station", embedding=[1.0] * config.EMBEDDING_DIM))
            db.commit()
            for status, entity_status in [("failed", "failed"), ("completed", "ok"), ("completed", "ok")]:
                job_id = f"job_live_{uuid4().hex[:8]}"
                ArticleRepository.create_job(db, job_id=job_id, filename="test", pipeline_type="live")
                editor_routes._run_live_preprocessing_worker(dataset_id, job_id)
                set_search_path(db, schema)
                assert db.execute(text("SELECT status FROM ingestion_jobs WHERE id=:id"), {"id": job_id}).scalar_one() == status
                assert db.execute(text("SELECT entity_extraction_status FROM articles")).scalar_one() == entity_status
            assert extractor.extract.call_count == 2
            assert db.execute(text("SELECT entity_key FROM article_entities")).scalar_one() == "delhi"
            assert db.execute(text("SELECT entity_signal_version FROM articles")).scalar_one() == config.ENTITY_EXTRACTION_VERSION
        finally:
            db.rollback()
            set_search_path(db, "public")
            DatasetRepository.delete_dataset(db, dataset_id)
            db.execute(text("DELETE FROM public.execution_records WHERE dataset_id=:id"), {"id": dataset_id})
            db.commit()
