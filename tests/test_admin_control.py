from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api import admin_routes


class FakeRds:
    def describe_db_instances(self, **_kwargs):
        return {"DBInstances": [{
            "DBInstanceIdentifier": "newsrec-demo",
            "DBInstanceStatus": "available",
            "DBInstanceClass": "db.t4g.micro",
            "Engine": "postgres",
            "AllocatedStorage": 20,
            "PubliclyAccessible": True,
            "InstanceCreateTime": datetime(2026, 12, 1, tzinfo=timezone.utc),
            "Endpoint": {"Address": "example.rds.amazonaws.com"},
        }]}

    def start_db_instance(self, **_kwargs):
        return {"DBInstance": {"DBInstanceStatus": "starting"}}

    def stop_db_instance(self, **_kwargs):
        return {"DBInstance": {"DBInstanceStatus": "stopping"}}


class FakeCe:
    def get_cost_and_usage(self, **_kwargs):
        return {"ResultsByTime": [{"Total": {"UnblendedCost": {"Amount": "4.25"}}}]}


class FakeFreeTier:
    def get_account_plan_state(self):
        return {
            "accountPlanRemainingCredits": {"amount": 157.65, "unit": "USD"},
            "accountPlanExpirationDate": datetime(2027, 2, 5, tzinfo=timezone.utc),
            "accountPlanType": "FREE",
            "accountPlanStatus": "ACTIVE",
        }


def client(monkeypatch):
    admin_routes._billing_cache.update({"expires": 0.0, "payload": None})
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "secret-token")
    monkeypatch.setattr(admin_routes, "_aws_clients", lambda: (FakeRds(), FakeCe(), FakeFreeTier()))
    app = FastAPI()
    app.include_router(admin_routes.router)
    return TestClient(app)


def test_admin_status_is_public(monkeypatch):
    response = client(monkeypatch).get("/api/admin/control/status")
    assert response.status_code == 200
    assert response.json()["rds"]["status"] == "available"


def test_worker_status_available_without_aws_control(monkeypatch):
    api = client(monkeypatch)
    monkeypatch.setattr(admin_routes, "_aws_clients", lambda: (_ for _ in ()).throw(
        HTTPException(status_code=503, detail="AWS control support is not installed.")
    ))
    monkeypatch.setattr(admin_routes.model_registry, "worker_status", lambda role: {
        "configured": True, "online": role == "live", "device": "GPU" if role == "live" else None,
    })
    response = api.get("/api/admin/control/status")
    assert response.status_code == 200
    assert response.json()["workers"]["live"]["online"] is True
    assert response.json()["rds"]["error"] == "AWS control support is not installed."


def test_admin_status_reports_rds_credit_and_cost(monkeypatch):
    response = client(monkeypatch).get(
        "/api/admin/control/status", headers={"X-Admin-Token": "secret-token"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["rds"]["status"] == "available"
    assert data["credits"]["remaining"] == 157.65
    assert data["costs"]["rds_total_to_date"] == 4.25
    assert data["costs"]["checked_at"]
    assert "7" in data["seven_day_warning"]


def test_admin_can_request_rds_stop(monkeypatch):
    response = client(monkeypatch).post(
        "/api/admin/control/rds/stop", headers={"X-Admin-Token": "secret-token"}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "stopping"


def test_admin_actions_still_require_token(monkeypatch):
    response = client(monkeypatch).post("/api/admin/control/rds/stop")
    assert response.status_code == 401


def test_admin_token_can_be_checked_without_changing_state(monkeypatch):
    response = client(monkeypatch).post(
        "/api/admin/control/authorize", headers={"X-Admin-Token": "secret-token"}
    )
    assert response.status_code == 200
    assert response.json() == {"authorized": True}
