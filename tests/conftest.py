import time

import pytest


@pytest.fixture
def models_on(monkeypatch):
    """Activate through the same API as the editor before testing neural operations."""
    from fastapi.testclient import TestClient
    import config
    from api.server import app
    from src import model_registry

    monkeypatch.setattr(config, "USE_NEURAL_MODELS", True)
    monkeypatch.setattr(model_registry, "server_models", model_registry.ServerModels())
    client = TestClient(app)
    status = client.post("/api/models/activate").json()
    deadline = time.monotonic() + 120
    while status["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(.1)
        status = client.get("/api/models/status").json()
    assert status["state"] == "ready", status
