"""Tests for pipeline observability, model lifecycle controls, and admin session auth."""
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
from api import admin_routes, model_routes, monitoring_routes
from db.connection import SessionLocal, ensure_schema
from db.models import ExecutionRecord, ExecutionStage
from db.monitoring_repository import MonitoringRepository
from monitoring.resource_monitor import take_snapshot
from monitoring.stage_timer import PipelineTracer
from src import model_registry as registry


def _monitoring_client():
    app = FastAPI()
    app.include_router(monitoring_routes.router)
    return TestClient(app)


def _model_client():
    app = FastAPI()
    app.include_router(model_routes.router)
    return TestClient(app)


class _FakeRds:
    def describe_db_instances(self, **_kwargs):
        return {
            "DBInstances": [{
                "DBInstanceIdentifier": "newsrec-demo",
                "DBInstanceStatus": "available",
                "DBInstanceClass": "db.t4g.micro",
                "Engine": "postgres",
                "AllocatedStorage": 20,
                "PubliclyAccessible": True,
                "InstanceCreateTime": datetime(2026, 12, 1, tzinfo=timezone.utc),
                "Endpoint": {"Address": "example.rds.amazonaws.com"},
            }]
        }

    def start_db_instance(self, **_kwargs):
        return {"DBInstance": {"DBInstanceStatus": "starting"}}

    def stop_db_instance(self, **_kwargs):
        return {"DBInstance": {"DBInstanceStatus": "stopping"}}


class _FakeCe:
    def get_cost_and_usage(self, **_kwargs):
        return {"ResultsByTime": [{"Total": {"UnblendedCost": {"Amount": "1.25"}}}]}


class _FakeFreeTier:
    def get_account_plan_state(self):
        return {
            "accountPlanRemainingCredits": {"amount": 100.0, "unit": "USD"},
            "accountPlanExpirationDate": datetime(2027, 2, 5, tzinfo=timezone.utc),
            "accountPlanType": "FREE",
            "accountPlanStatus": "ACTIVE",
        }


def test_pipeline_tracer_persists_stages_events_and_exports():
    ensure_schema()
    db = SessionLocal()
    rec_id = None
    try:
        rec = MonitoringRepository.create_record(
            db,
            job_type="ingestion",
            dataset_id="default",
            dataset_name="Default",
            pipeline_type="cached",
            environment="test",
            pipeline_version="v-test",
            source_filename="unit.csv",
            execution_target="local_cpu",
        )
        rec_id = rec.id
        tracer = PipelineTracer(db, rec_id, planned_stages=[("csv_parsing", 1), ("article_storage", 2), ("transaction_commit", 3)])
        tracer.start_stage("csv_parsing", stage_order=1)
        tracer.finish_stage("csv_parsing", articles_processed=12)
        tracer.skip_stage("article_storage", reason="nothing changed")
        tracer.start_stage("transaction_commit", stage_order=3)
        tracer.finish_stage("transaction_commit", articles_processed=12)
        tracer.log_event("info", "Completed unit pipeline", stage_name="transaction_commit")
        tracer.maybe_record_resource_sample(take_snapshot().to_dict(), source="backend")
        MonitoringRepository.finish_record(
            db,
            rec_id,
            status="completed",
            duration_ms=250.0,
            articles_total=12,
            articles_success=12,
            stage_timings=tracer.stage_timings(),
        )

        client = _monitoring_client()
        resp = client.get(f"/api/monitoring/records/{rec_id}")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["stage_telemetry_available"] is True
        stage_names = [s["stage_name"] for s in payload["stages"]]
        assert "csv_parsing" in stage_names
        assert any(e["message"] == "Completed unit pipeline" for e in payload["events"])
        assert len(payload["resource_samples"]) >= 1

        exp_json = client.get(f"/api/monitoring/records/{rec_id}/export?format=json")
        assert exp_json.status_code == 200
        assert exp_json.json()["record"]["id"] == rec_id

        exp_csv = client.get(f"/api/monitoring/records/{rec_id}/export?format=csv")
        assert exp_csv.status_code == 200
        assert "csv_parsing" in exp_csv.text
    finally:
        if rec_id:
            db.query(ExecutionRecord).filter(ExecutionRecord.id == rec_id).delete()
            db.commit()
        db.close()


def test_historical_record_without_stages_reports_honest_note():
    ensure_schema()
    db = SessionLocal()
    rec_id = None
    try:
        rec = MonitoringRepository.create_record(
            db,
            job_type="ingestion",
            dataset_id="default",
            environment="test",
        )
        rec_id = rec.id
        MonitoringRepository.finish_record(
            db,
            rec_id,
            status="completed",
            duration_ms=100.0,
            articles_total=5,
            articles_success=5,
        )

        resp = _monitoring_client().get(f"/api/monitoring/records/{rec_id}")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["stage_telemetry_available"] is False
        assert payload["stages"] == []
        assert "Detailed stage measurements" in payload["telemetry_note"]
    finally:
        if rec_id:
            db.query(ExecutionRecord).filter(ExecutionRecord.id == rec_id).delete()
            db.commit()
        db.close()


def test_orphaned_records_transition_to_interrupted():
    ensure_schema()
    db = SessionLocal()
    rec_id = None
    try:
        rec = MonitoringRepository.create_record(
            db,
            job_type="live_ingestion",
            dataset_id="default",
        )
        rec_id = rec.id
        MonitoringRepository.upsert_stage(
            db,
            record_id=rec_id,
            stage_name="embedding_generation",
            status="running",
            stage_order=1,
        )
        updated = MonitoringRepository.mark_orphaned_records_interrupted(db)
        assert updated >= 1
        db.expire_all()
        reloaded = db.query(ExecutionRecord).filter(ExecutionRecord.id == rec_id).one()
        stage = db.query(ExecutionStage).filter(
            ExecutionStage.record_id == rec_id,
            ExecutionStage.stage_name == "embedding_generation",
        ).one()
        assert reloaded.status == "interrupted"
        assert stage.status == "interrupted"
    finally:
        if rec_id:
            db.query(ExecutionRecord).filter(ExecutionRecord.id == rec_id).delete()
            db.commit()
        db.close()


def test_segregated_latency_endpoints_and_scoped_storage():
    ensure_schema()
    monitoring_routes.record_live_query(
        method="postgresql_precomputed_rerank",
        query_type="similar",
        timings={"total_ms": 3.2, "stages_ms": {"db_fetch_ms": 2.9}},
        source="postgresql",
        dataset_id="default",
        category="precomputed_serve",
    )
    monitoring_routes.record_live_query(
        method="hybrid+rerank",
        query_type="search",
        timings={"total_ms": 42.5, "stages_ms": {"dense_ms": 18.0, "bm25_ms": 9.0}},
        source="live",
        dataset_id="default",
        category="semantic_search",
    )
    client = _monitoring_client()
    stats = client.get("/api/monitoring/live/stats")
    assert stats.status_code == 200
    by_ep = stats.json()["by_endpoint"]
    assert by_ep["precomputed_serve"]["total_requests"] >= 1
    assert by_ep["semantic_search"]["total_requests"] >= 1

    storage = client.get("/api/monitoring/database/storage?dataset=default")
    assert storage.status_code == 200
    assert bool(storage.json()["scope_dataset_id"])
    assert storage.json()["scope_schema"] != "public" or storage.json()["total_articles"] >= 0

    health = client.get("/api/monitoring/health")
    assert health.status_code == 200
    assert "services" in health.json()

    events = client.get("/api/monitoring/events?limit=5")
    assert events.status_code == 200
    assert "events" in events.json()


def test_resource_monitor_non_blocking_snapshot():
    snap1 = take_snapshot().to_dict()
    snap2 = take_snapshot().to_dict()
    assert snap1["measurement_source"] == "backend_process"
    assert snap2["disk_io_scope"] == "cumulative_process_total"
    assert snap2["cpu_count"] >= 1
    assert snap2["host_ram_total_mb"] > 0

    cur = _monitoring_client().get("/api/monitoring/resources/current")
    assert cur.status_code == 200
    assert cur.json()["pid"] > 0


def test_model_details_and_unload_busy_guard(monkeypatch):
    monkeypatch.setattr(config, "USE_NEURAL_MODELS", True)
    models = registry.ServerModels()
    monkeypatch.setattr(registry, "server_models", models)

    # status() keeps its exact 3-key compatibility dict
    assert set(models.status().keys()) == {"state", "backend", "device"}
    client = _model_client()
    details = client.get("/api/models/details")
    assert details.status_code == 200
    body = details.json()
    assert "embedder" in body and "reranker" in body

    models._state = "ready"
    models.embedder = object()
    models._embed_busy = 1
    busy_resp = client.post("/api/models/embedder/unload")
    assert busy_resp.status_code == 409

    models._embed_busy = 0
    ok_resp = client.post("/api/models/embedder/unload")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["embedder"]["state"] == "unloaded"


def test_owner_session_cookie_and_active_job_rds_guard(monkeypatch):
    admin_routes._billing_cache.update({"expires": 0.0, "payload": None})
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "owner-secret")
    monkeypatch.setattr(admin_routes, "_aws_clients", lambda: (_FakeRds(), _FakeCe(), _FakeFreeTier()))

    app = FastAPI()
    app.include_router(admin_routes.router)
    client = TestClient(app)

    # Unauthenticated mutation fails
    assert client.post("/api/admin/control/rds/stop").status_code == 401

    # Login sets HttpOnly signed cookie
    login = client.post("/api/admin/control/session", json={"token": "owner-secret"})
    assert login.status_code == 200
    assert login.json()["authenticated"] is True
    assert client.get("/api/admin/control/session").json()["authenticated"] is True

    # Cookie authorizes active-job guard -> 409 when jobs running
    monkeypatch.setattr(admin_routes, "_count_active_jobs_safe", lambda: 2)
    blocked = client.post("/api/admin/control/rds/stop")
    assert blocked.status_code == 409

    # When 0 active jobs, cookie allows stop without re-entering header token
    monkeypatch.setattr(admin_routes, "_count_active_jobs_safe", lambda: 0)
    stopped = client.post("/api/admin/control/rds/stop")
    assert stopped.status_code == 200
    assert stopped.json()["status"] == "stopping"

    # Logout revokes session
    logout = client.delete("/api/admin/control/session")
    assert logout.status_code == 200
    assert client.post("/api/admin/control/rds/stop").status_code == 401
