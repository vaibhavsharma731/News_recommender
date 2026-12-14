"""Live operations should reflect real work and never leak notebook connection details."""
import pytest
from fastapi import Response

from api import gpu_routes, monitoring_routes
from monitoring import activity
from src import compute_control as control


def test_activity_during_compute(monkeypatch):
    monkeypatch.setattr(gpu_routes, "_runs", {
        "live": dict(provider="colab", state="ready", url="private", message="private", auto_stop=False),
    })
    job = dict(role="v2c", state="releasing", result="completed", target="private",
               confirmed=None, metrics=dict(processed=21, phase="Publishing", token="private",
                                            devices=[dict(usage=60, used=20, total=100, url="private")]))
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "local-operator")
    monkeypatch.setattr(gpu_routes.jobs, "status", lambda: dict(job=job, enabled=True))
    response = Response()

    @control.managed("live")
    def run(job_id, dataset_id):
        control.progress(job_id, 3, 10, "STAGE:EMBEDDING|private")
        control.batch(job_id)
        data = monitoring_routes.activity(response)
        assert "private" not in str(data)
        assert not data["queue_unknown"]
        panel = data["pipelines"]
        assert panel["live"]["worker"]["provider"] == "colab"
        local, = panel["live"]["local"]
        assert local["phase"] == "Embedding" and local["dataset"] == dataset_id
        assert local["batches"] == 1 and local["processed"] == 3 and local["total"] == 10
        assert panel["v2c"]["kaggle"]["state"] == "releasing"
        assert panel["v2c"]["kaggle"]["processed"] == 21
        assert "devices" not in panel["v2c"]["kaggle"]
        protected = monitoring_routes.activity(response, "local-operator")
        assert protected["pipelines"]["v2c"]["kaggle"]["devices"][0]["usage"] == 60
        assert "private" not in str(protected)
        assert response.headers["Cache-Control"] == "no-store"
        header = gpu_routes.header(activity=True)
        assert header["states"]["live"] == ["working"]
        assert header["states"]["v2c"] == ["releasing"]
        assert "private" not in str(header)

    run("job", "example")
    monkeypatch.setattr(gpu_routes.jobs, "status", lambda: dict(job=None, error="private"))
    result = monitoring_routes.activity(response)
    assert not result["pipelines"]["live"]["local"]
    assert result["queue_unknown"] and "private" not in str(result)


def test_requests_count_errors_and_empty_separately(monkeypatch):
    from collections import deque
    monkeypatch.setitem(activity._requests, "live", deque(maxlen=150))
    samples = iter([1, 1.2, 2, 3, 4, 4.01])
    monkeypatch.setattr(activity, "monotonic", lambda: next(samples))
    with activity.serving("live") as sample:
        assert activity.traffic("live")["inflight"] == 1
        sample["count"] = 2
    with activity.serving("live") as sample:
        sample["count"] = 0
    with pytest.raises(ValueError), activity.serving("live"):
        raise ValueError()
    metrics = activity.traffic("live")
    assert metrics["samples"] == 3 and not metrics["inflight"]
    assert metrics["empty"] == metrics["errors"] == metrics["within_target"] == 1
    assert metrics["p95_ms"] == 1000
