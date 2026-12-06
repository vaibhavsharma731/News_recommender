"""Run against two disposable PostgreSQL databases with NEWSREC_CACHED_DATABASE_URL set."""
import uuid
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from api.server import app
from api import editor_routes, server
from api.store_routing import dataset_store, refresh_default_store
from api.model_routes import require_models
from db import connection
from db.models import Article


def test_default_dataset_routes_to_cached_storage():
    assert dataset_store("default") == "cached"
    assert dataset_store(" default ") == "cached"
    assert refresh_default_store() == "cached"
    assert dataset_store("sb:edition") == "cached"
    assert dataset_store("live_edition") == "live"


def test_default_reader_status_is_empty_until_supabase_dataset_exists(monkeypatch):
    class EmptySession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(server, "SessionLocal", EmptySession)
    monkeypatch.setattr(server.DatasetRepository, "get_dataset_identity", lambda *_args: None)
    monkeypatch.setattr(server, "_get_dataset_identity", lambda *_args: None)
    status = server.status(pipeline="384d", dataset="default")
    facets = server.sections(pipeline="384d", dataset="default")
    assert status["database_empty"] is True
    assert status["total_articles"] == 0
    assert facets["sections"] == []


def test_health_reports_the_active_database_host(monkeypatch):
    pool = SimpleNamespace(url=make_url(
        "postgresql+psycopg2://app:secret@aws-0-ap-south-1.pooler.supabase.com:5432/postgres"
    ))

    def unavailable():
        raise OperationalError("connect", {}, Exception("offline"))

    pool.connect = unavailable
    monkeypatch.setattr(connection, "active_engine", lambda: pool)
    monkeypatch.setattr(connection, "cached_engine", pool)
    health = connection.check_db_health()
    assert health["store"] == "supabase"
    assert health["host"] == "aws-0-ap-south-1.pooler.supabase.com"
    assert health["database"] == "postgres"
    assert health["user"] == "app"
    assert "secret" not in str(health)


@pytest.mark.skipif(connection.cached_engine is None, reason="requires two PostgreSQL databases")
def test_physical_routing_and_independent_cached_reader(monkeypatch, tmp_path):
    client = TestClient(app)
    suffix = uuid.uuid4().hex[:12]
    created = []
    try:
        for pipeline, pool in (("cached", connection.cached_engine), ("live", connection.engine)):
            response = client.post("/api/datasets", json={"name": f"Isolation {suffix}", "pipeline_type": pipeline})
            assert response.status_code == 200, response.text
            ds = response.json()["dataset"]
            created.append(ds)
            other = connection.engine if pipeline == "cached" else connection.cached_engine
            for target, expected in ((pool, True), (other, False)):
                with target.connect() as conn:
                    assert conn.scalar(text("SELECT EXISTS(SELECT FROM public.datasets WHERE id=:id)"),
                                       {"id": ds["id"]}) is expected
        cached, live = created
        with connection.use_store("cached"), connection.SessionLocal() as db:
            connection.set_search_path(db, cached["schema_name"])
            db.add(Article(id="anchor", title="Cached anchor"))
            db.commit()
        clone = client.post(f"/api/datasets/{live['id']}/clone", json={"source_dataset_id": cached["id"]})
        assert clone.status_code == 400, clone.text
        assert "disabled" in clone.json()["detail"]
        assert client.get("/api/datasets/default").json()["id"] == cached["id"]

        def offline(*args):
            raise OperationalError("simulated primary outage", {}, None)

        event.listen(connection.engine, "checkout", offline)
        try:
            listing = client.get("/api/datasets", params={"pipeline_type": "cached"}).json()
            assert cached["id"] in {d["id"] for d in listing["datasets"]}
            assert listing["unavailable_stores"] == []
            response = client.post("/api/recommend", json={"article_id": "anchor", "dataset": cached["id"]})
            assert response.status_code == 200, response.text
            assert response.json()["source_article"]["title"] == "Cached anchor"
            storage = client.get("/api/admin/control/storage").json()["stores"]
            assert storage["supabase"]["used_bytes"] > 0 and storage["primary"]["state"] == "unreachable"
            worker_store = Future()
            def capture_worker(*args, **kwargs):
                worker_store.set_result(connection.active_engine())

            monkeypatch.setattr(editor_routes, "run_ingestion_pipeline", capture_worker)
            monkeypatch.setattr(editor_routes, "UPLOAD_DIR", tmp_path)
            monkeypatch.setitem(app.dependency_overrides, require_models, lambda: None)
            uploaded = client.post("/api/db/upload-csv", params={"dataset": cached["id"]},
                                   files={"file": ("example.csv", b"id,title\n1,Example\n")})
            assert uploaded.status_code == 200, uploaded.text
            assert worker_store.result(timeout=5) is connection.cached_engine
            job = client.get("/api/db/jobs/" + uploaded.json()["job_id"])
            assert job.status_code == 200, job.text
        finally:
            event.remove(connection.engine, "checkout", offline)
    finally:
        connection.reset_search_path()
        for ds in reversed(created):
            assert client.delete(f"/api/datasets/{ds['id']}").status_code == 200
