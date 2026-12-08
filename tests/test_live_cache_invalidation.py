"""Partially committed Live ingestion must not leave stale cached responses."""
import uuid

import numpy as np
import pytest

import config
from api import editor_routes
from api.editor_routes import _run_live_csv_worker
from api.server import _rec_cache, invalidate_dataset_runtime
from db.connection import SessionLocal, resolve_schema, set_search_path
from db.dataset_repository import DatasetRepository
from db.repository import ArticleRepository

CSV = (
    "id,title,description,body,section,subsection,date,page_views,unique_users\n"
    "cache_art_1,Breaking AI News,Summary of AI news,Full body about AI,technology,ai,2026-11-20T10:00:00Z,500,300\n"
    "cache_art_2,Global Market Updates,Stock markets rise,Markets rise across Asia,business,markets,2026-11-20T11:00:00Z,800,450\n"
    "cache_art_3,Monsoon Alert,Mumbai rain update,Heavy rain in Mumbai,india,weather,2026-11-20T12:00:00Z,300,200\n"
)


class _Encoder:
    device = "cpu"

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)


@pytest.fixture
def live_dataset():
    dataset_id = f"test_cache_{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        DatasetRepository.create_dataset(db, "Cache invalidation", dataset_id=dataset_id,
                                         pipeline_type="live")
    yield dataset_id
    with SessionLocal() as db:
        DatasetRepository.delete_dataset(db, dataset_id)
        db.execute(__import__("sqlalchemy").text(
            "DELETE FROM public.execution_records WHERE dataset_id=:ds"), {"ds": dataset_id})
        db.commit()
    invalidate_dataset_runtime(dataset_id)


def test_failed_partial_ingestion_invalidates_recommendation_cache(live_dataset, monkeypatch):
    import tempfile
    from pathlib import Path

    monkeypatch.setattr(config, "LIVE_ENTITY_EXTRACTION_ENABLED", False)
    monkeypatch.setattr(editor_routes, "get_embedder", lambda role=None: _Encoder())

    workdir = tempfile.TemporaryDirectory()
    csv_path = Path(workdir.name) / "articles.csv"
    csv_path.write_text(CSV, encoding="utf-8")
    job_id = f"job_{uuid.uuid4().hex[:6]}"
    with SessionLocal() as db:
        schema = resolve_schema(db, live_dataset)
        set_search_path(db, schema)
        ArticleRepository.create_job(db, job_id=job_id, filename="articles.csv",
                                     pipeline_type="live")

    _rec_cache.set("sentinel-cache-key", {"sentinel": True})
    assert _rec_cache.get("sentinel-cache-key") is not None

    def boom(db, ids, vectors, **kwargs):
        raise RuntimeError("forced write failure")

    monkeypatch.setattr(ArticleRepository, "bulk_set_embeddings", boom)
    _run_live_csv_worker(live_dataset, job_id, csv_path)
    workdir.cleanup()

    with SessionLocal() as db:
        set_search_path(db, schema)
        job = ArticleRepository.get_job(db, job_id)
        assert job.status == "failed"
    # The failed worker committed what it could, so cached responses computed
    # against the pre-failure state must be gone.
    assert _rec_cache.get("sentinel-cache-key") is None


def test_runtime_invalidation_clears_recommendation_cache():
    _rec_cache.set("another-key", {"x": 1})
    assert _rec_cache.get("another-key") is not None
    invalidate_dataset_runtime("some_dataset")
    assert _rec_cache.get("another-key") is None
