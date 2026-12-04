from fastapi.testclient import TestClient

from api.production_server import app


def test_public_production_routes_are_read_only_except_recommend():
    mutating = set()
    for route in app.router.routes:
        path = getattr(route, "path", "")
        for method in set(getattr(route, "methods", ()) or ()):
            if method in {"POST", "PUT", "PATCH", "DELETE"}:
                mutating.add((method, path))

    assert mutating == {("POST", "/api/recommend")}


def test_reader_and_static_routes_remain_available():
    paths = {getattr(route, "path", "") for route in app.router.routes}
    assert "/" in paths
    assert "/api/articles" in paths
    assert "/api/articles/{article_id}" in paths
    assert "/api/recommend" in paths
    assert "/api/sections" in paths


def test_mutating_urls_do_not_resolve_to_hidden_routes():
    client = TestClient(app)
    assert client.post("/api/db/clear?dataset=default").status_code == 404
    assert client.post("/api/models/activate").status_code == 404
    # A GET route exists at this path, so Starlette correctly reports that the
    # DELETE method itself is unavailable.
    assert client.delete("/api/datasets/not-real").status_code == 405
