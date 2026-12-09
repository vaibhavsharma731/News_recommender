import io
import json
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import config
from api.server import app
from api.model_routes import require_live_models, require_models
from src import model_registry as registry


def test_fresh_server_and_monitor_leave_neural_libraries_unloaded():
    subprocess.run([sys.executable, "-c", """
import sys
from api.server import app
from monitoring.resource_monitor import take_snapshot
take_snapshot()
loaded = {"torch", "transformers", "sentence_transformers"}.intersection(sys.modules)
assert not loaded, loaded
"""], check=True)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "USE_NEURAL_MODELS", True)
    monkeypatch.setattr(config, "PRECOMPUTE_MODEL_URL", "https://worker.invalid")
    monkeypatch.setattr(config, "LIVE_MODEL_URL", "")
    monkeypatch.setattr(config, "REMOTE_MODEL_URL", "https://worker.invalid")
    monkeypatch.setattr(registry, "server_models", registry.ServerModels())
    monkeypatch.setattr(registry, "_cache", {})
    monkeypatch.setattr(registry, "_runtime_remote_strict", False)
    return TestClient(app)


def activate(client):
    result = client.post("/api/models/activate").json()
    deadline = time.monotonic() + 5
    while result["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(.01)
        result = client.get("/api/models/status").json()
    return result


def test_off_allows_live_articles_but_guards_neural_work(client, monkeypatch):
    load = Mock(side_effect=AssertionError("model loaded while off"))
    monkeypatch.setattr(registry, "_build_embedder", load)
    assert client.get("/api/models/status").json()["state"] == "off"
    assert client.post("/api/db/preprocess-live", json={"dataset": "example"}).status_code == 409
    monkeypatch.setattr("api.server._get_dataset_identity", lambda _: {"pipeline_type": "live"})
    monkeypatch.setattr("api.server.resolve_schema", lambda *_: "example")
    monkeypatch.setattr("api.server.set_search_path", lambda *_: None)
    monkeypatch.setattr("api.server.ArticleRepository.get_article", lambda *_: object())
    monkeypatch.setattr("api.server._compute_live_article_recommendations", lambda *_: {"recommendations": []})
    assert client.post("/api/recommend", json={"query": "news", "dataset": "example"}).status_code == 409
    result = client.post("/api/recommend", json={"article_id": "1", "dataset": "example", "fresh_live_run": True})
    assert result.status_code == 200
    load.assert_not_called()


@pytest.mark.parametrize("saved_version", ["previous", None])
def test_reader_returns_published_rows_with_models_off(client, monkeypatch, saved_version):
    from api import server
    from unittest.mock import MagicMock

    monkeypatch.setattr(server, "_get_dataset_identity", lambda _: {"pipeline_type": "cached", "schema_name": "example"})
    monkeypatch.setattr(server, "SessionLocal", MagicMock())
    monkeypatch.setattr(server, "_rec_cache", server.RecommendationCache())
    monkeypatch.setattr(server, "get_recommender", lambda *_: pytest.fail("saved lookup requested a model"))
    monkeypatch.setattr(server.ArticleRepository, "get_article", lambda *_: Mock(
        section="", to_dict=lambda: {"id": "source", "title": "Source"}))
    rows = [{"id": "candidate", "title": "Candidate", "rank": 1, "score": .7,
             "pipeline_version": saved_version}] if saved_version else []
    lookup = Mock(return_value=rows)
    monkeypatch.setattr(server.ArticleRepository, "get_precomputed_recommendations", lookup)
    response = client.post("/api/recommend", json={"article_id": "source", "top_k": 10, "diversify": False})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["source"] == "postgresql"
    assert data["requires_recompute"] == bool(rows)
    assert [r["article"]["id"] for r in data["recommendations"]] == [r["id"] for r in rows]
    if rows:
        assert data["recommendations"][0]["pipeline_version"] == saved_version
    assert lookup.call_args.kwargs.get("pipeline_version") is None
    assert lookup.call_args.kwargs["diversify"] is False


@pytest.mark.parametrize("worker", ["healthy", "offline", "unauthorized"])
def test_worker_selection_and_reranker_reuse(client, monkeypatch, worker):
    def request(req, timeout):
        if worker == "offline":
            raise OSError("worker offline")
        if req.full_url.endswith("/health"):
            return io.BytesIO(b'{"status":"ok","device":"cuda"}')
        assert req.full_url.endswith("/embed")
        assert req.get_header("X-worker-token") == "test-token"
        if worker == "unauthorized":
            raise OSError("unauthorized")
        return io.BytesIO(json.dumps({"vectors": [[0.1] * config.EMBEDDING_DIM]}).encode())

    monkeypatch.setattr(config, "REMOTE_MODEL_TOKEN", "test-token")
    monkeypatch.setattr(registry.urllib.request, "urlopen", request)
    local = Mock()
    reranker = Mock()
    monkeypatch.setattr(registry, "_local_embedder", local)
    monkeypatch.setattr(registry, "_local_reranker", reranker)
    def embed_request(session, url, **kwargs):
        assert session.headers["X-Worker-Token"] == "test-token"
        if worker == "unauthorized":
            raise OSError("unauthorized")
        response = Mock()
        response.json.return_value = {"vectors": [[0.1] * config.EMBEDDING_DIM]}
        return response

    monkeypatch.setattr(registry.requests.Session, "post", embed_request)
    result = activate(client)
    assert result["state"] == "ready"
    reranker.assert_not_called()
    assert registry.get_embedder() is registry.server_models.embedder
    assert activate(client)["state"] == result["state"]
    result = {key: result[key] for key in ("state", "backend", "device")}
    if worker == "healthy":
        assert result == {"state": "ready", "backend": "remote", "device": "cuda"}
        assert isinstance(registry.get_cross_encoder(), registry.RemoteCrossEncoderClient)
        local.assert_not_called()
    else:
        assert result == {"state": "ready", "backend": "local", "device": "cpu"}
        local.assert_called_once_with(config.EMBEDDING_MODEL, "cpu")
        assert registry.get_cross_encoder() is reranker.return_value
        reranker.assert_called_once_with(config.RERANKER_MODEL, "cpu")


def test_concurrent_activation_and_retry(client, monkeypatch):
    release = threading.Event()

    def fail(*args, **kwargs):
        assert release.wait(timeout=5)
        raise OSError("unavailable")

    load = Mock(side_effect=fail)
    monkeypatch.setattr(registry, "_build_embedder", load)
    try:
        for _ in range(2):
            assert client.post("/api/models/activate").json()["state"] == "loading"
        assert client.get("/api/models/status").json()["state"] == "loading"
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while registry.server_models.status()["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(.01)
    assert registry.server_models.status()["state"] == "error"
    load.assert_called_once()
    load.side_effect = None
    assert activate(client)["state"] == "ready"
    assert load.call_count == 2


def test_light_mode_stays_disabled(client, monkeypatch):
    monkeypatch.setattr(config, "USE_NEURAL_MODELS", False)
    load = Mock()
    monkeypatch.setattr(registry, "_build_embedder", load)
    assert activate(client)["state"] == "disabled"
    load.assert_not_called()


def test_runtime_worker_url_is_https_verified_and_activated(client, monkeypatch):
    calls = []

    def request(req, timeout):
        calls.append(req.full_url)
        if req.full_url.endswith("/health"):
            return io.BytesIO(json.dumps({"status":"ok","device":"cuda","reranker_model":config.RERANKER_MODEL}).encode())
        if req.full_url.endswith("/rerank"):
            return io.BytesIO(b'{"logits":[0.1]}')
        assert req.full_url.endswith("/embed")
        return io.BytesIO(json.dumps({"vectors": [[0.1] * config.EMBEDDING_DIM]}).encode())

    monkeypatch.setattr(registry.urllib.request, "urlopen", request)
    monkeypatch.setattr(registry, "_build_embedder", Mock())
    rejected = client.post("/api/models/remote", json={"url": "http://worker.example"})
    assert rejected.status_code == 400

    result = client.post("/api/models/remote", json={"url": "https://worker.example/"})
    assert result.status_code == 200, result.text
    assert result.json()["remote_url"] == "https://worker.example"
    assert result.json()["remote_device"] == "cuda"
    assert calls[:2] == ["https://worker.example/health", "https://worker.example/embed"]


def test_ui_configured_worker_never_falls_back_to_local_cpu(client, monkeypatch):
    monkeypatch.setattr(registry, "verify_remote_worker", lambda *args, **kwargs: {"device": "cuda"})
    monkeypatch.setattr(registry, "_build_embedder", Mock())
    monkeypatch.setattr(registry, "_local_embedder", Mock(side_effect=AssertionError("CPU fallback used")))
    registry.server_models.configure_remote("https://worker.example")
    client_model = registry.RemoteEmbedderClient("https://worker.example", strict_remote=True)
    monkeypatch.setattr(client_model._session, "post", Mock(side_effect=OSError("worker stopped")))
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        client_model.encode(["story"])


def test_v2_worker_verification_checks_reranker_compatibility_and_rerank(monkeypatch):
    v1_health = json.dumps({
        "status": "ok",
        "device": "cuda",
        "reranker_model": "BAAI/bge-reranker-base",
    }).encode()
    monkeypatch.setattr(registry.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(v1_health))
    with pytest.raises(ValueError, match="incompatible remote reranker"):
        registry.verify_remote_worker("https://worker.example")

    calls = []
    v2_health = json.dumps({
        "status": "ok",
        "device": "cuda",
        "reranker_model": config.RERANKER_MODEL,
        "reranker_revision": config.RERANKER_REVISION,
    }).encode()

    def v2_request(req, timeout):
        calls.append(req.full_url)
        if req.full_url.endswith("/health"):
            return io.BytesIO(v2_health)
        if req.full_url.endswith("/embed"):
            return io.BytesIO(json.dumps({"vectors": [[0.1] * config.EMBEDDING_DIM]}).encode())
        if req.full_url.endswith("/rerank"):
            return io.BytesIO(json.dumps({"logits": [0.85]}).encode())
        raise AssertionError(req.full_url)

    monkeypatch.setattr(registry.urllib.request, "urlopen", v2_request)
    health = registry.verify_remote_worker("https://worker.example")
    assert health["reranker_model"] == config.RERANKER_MODEL
    assert calls == [
        "https://worker.example/health",
        "https://worker.example/embed",
        "https://worker.example/rerank",
    ]


def test_live_ingestion_gate_uses_live_worker_with_neural_off(monkeypatch):
    monkeypatch.setattr(config, "USE_NEURAL_MODELS", False)
    monkeypatch.setattr(config, "PRECOMPUTE_MODEL_URL", "")
    monkeypatch.setattr(config, "LIVE_MODEL_URL", "https://live.example")
    require_live_models()
    with pytest.raises(HTTPException) as exc:
        require_models()
    assert exc.value.status_code == 409
    monkeypatch.setattr(config, "LIVE_MODEL_URL", "")
    with pytest.raises(HTTPException, match="Connect the Live Kaggle worker"):
        require_live_models()


def test_precompute_worker_activates_csv_gate_on_render(monkeypatch):
    monkeypatch.setattr(config, "USE_NEURAL_MODELS", False)
    monkeypatch.setattr(config, "PRECOMPUTE_MODEL_URL", "")
    monkeypatch.setattr(config, "REMOTE_MODEL_URL", "")
    monkeypatch.setattr(registry, "server_models", registry.ServerModels())
    monkeypatch.setattr(registry, "verify_remote_worker", lambda *_args, **_kwargs: {"device": "cuda"})
    monkeypatch.setattr(registry, "_build_embedder", Mock(return_value=Mock()))
    with pytest.raises(HTTPException) as exc:
        require_models()
    assert exc.value.status_code == 409
    registry.server_models.configure_remote("https://precompute.example")
    deadline = time.monotonic() + 5
    while registry.server_models.status()["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(.01)
    assert config.USE_NEURAL_MODELS is True
    assert registry.server_models.status()["state"] == "ready"
    require_models()


def test_live_embedder_never_uses_render_cpu_fallback(monkeypatch):
    monkeypatch.setattr(config, "LIVE_MODEL_URL", "https://live.example")
    monkeypatch.setattr(registry, "_cache", {})
    monkeypatch.setattr(registry, "_remote_health", lambda _: {"status": "ok", "device": "cuda:0"})
    monkeypatch.setattr(registry, "_local_embedder", Mock(side_effect=AssertionError("CPU fallback used")))
    embedder = registry.get_embedder(role="live")
    assert isinstance(embedder, registry.RemoteEmbedderClient)
    assert embedder.strict_remote is True
    monkeypatch.setattr(embedder._session, "post", Mock(side_effect=OSError("worker stopped")))
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        embedder.encode(["story"])
