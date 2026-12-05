from fastapi.testclient import TestClient

from api.production_server import app


def test_recommend_reaches_request_validation_without_operator_token():
    client = TestClient(app)
    assert client.post("/api/recommend", json={"year": "invalid"}).status_code == 422


def test_reader_and_static_routes_remain_available():
    paths = {getattr(route, "path", "") for route in app.router.routes}
    assert "/" in paths
    assert "/api/articles" in paths
    assert "/api/articles/{article_id}" in paths
    assert "/api/recommend" in paths
    assert "/api/sections" in paths
    assert "/api/connection-health" in paths


def test_production_mutations_require_operator_token(monkeypatch):
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "test-operator-token")
    client = TestClient(app)
    assert client.post("/api/db/clear?dataset=default").status_code == 401
    assert client.post("/api/models/activate").status_code == 401
    assert client.delete("/api/datasets/not-real").status_code == 401
