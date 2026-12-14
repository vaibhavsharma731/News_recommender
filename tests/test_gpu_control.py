"""Exercise the dashboard without paid jobs, model downloads or live credentials."""
import ast
from contextlib import nullcontext
from datetime import datetime, timedelta
import hmac
import json
from threading import Event, Thread
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import gpu_routes as gpu, kaggle_provider as kaggle
from src import compute_control as control, inference_cache as cache
from src.model_registry import _rerank_payload

AUTH = {"X-Admin-Token": "test-admin"}
URL = "https://test.trycloudflare.com"
RUN = "a" * 48


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "test-admin")
    monkeypatch.setenv("NEWSREC_DASHBOARD_URL", "https://news.example.org")
    monkeypatch.setenv("KAGGLE_USERNAME", "testowner")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-kaggle-token")
    monkeypatch.setenv("NEWSREC_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("NEWSREC_CHECKPOINTS", "1")
    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    monkeypatch.setattr(gpu.config, "REMOTE_MODEL_TOKEN", "test-secret")
    monkeypatch.setattr(gpu.config, "LIVE_CPU", False)
    monkeypatch.setattr(gpu, "_runs", {})
    monkeypatch.setattr(gpu, "_quota", {})
    monkeypatch.setattr(control, "_last", {})
    monkeypatch.setattr(gpu, "Thread", lambda **kw: NS(start=lambda: None))
    app = FastAPI()
    app.include_router(gpu.router)
    with TestClient(app) as c:
        yield c


def test_permissions_and_colab(client):
    path = gpu.PREFIX
    for suffix in ("", "/quota"):
        assert client.get(path + suffix).status_code == 401
    for action in ("stop", "start", "download", "pause"):
        assert client.post(path, json=dict(role="live", action=action)).status_code == 401
    for role in kaggle.NOTEBOOKS:
        body = dict(role=role, action="colab")
        content = client.post(path, json=body, headers=AUTH).text
        assert "START_WORKER = True" in content
        assert "news.example.org" in content and "test-secret" not in content
        assert "fake-kaggle-token" not in content and "test-admin" not in content
        assert client.post(path, json=body, headers=AUTH).status_code == 409
        assert gpu._runs[role]["run"] not in client.get(path, headers=AUTH).text
        assert client.get(path + "/header").json()[role] == dict(provider="colab", state="waiting")
    assert client.post(path, json=dict(role="live", action="start"), headers=AUTH).status_code == 409


def test_pairing_fails_closed_and_releases(client, monkeypatch):
    role = "live"
    client.post(gpu.PREFIX, headers=AUTH, json=dict(role=role, action="colab"))
    r = gpu._runs[role]
    pair = gpu.PREFIX + "/pair"
    body = dict(role=role, run=r["run"], url=URL)
    assert client.post(pair, json={**body, "run": RUN}).status_code == 403
    for bad in ("http://localhost", URL + ".invalid", URL + "/path", "https://127.0.0.1"):
        assert client.post(pair, json={**body, "url": bad}).status_code == 422
    def get(url, params, timeout, allow_redirects):
        assert not allow_redirects and url == URL + "/newsrec/proof"
        msg = "|".join(("colab", role, r["run"], URL, params["challenge"]))
        return NS(status_code=200, json=lambda: dict(proof=hmac.digest(secret, msg.encode(), "sha256").hex()))
    secret = b"bad"
    monkeypatch.setattr(gpu.requests, "get", get)
    assert client.post(pair, json=body).status_code == 409
    assert "url" not in r
    secret = b"test-secret"
    monkeypatch.setattr(gpu.config, "LIVE_MODEL_URL", "prior")
    monkeypatch.setattr(gpu.model_registry.server_models, "configure_remote",
                        lambda url, role: setattr(gpu.config, "LIVE_MODEL_URL", url))
    assert client.post(pair, json=body).status_code == 200
    assert gpu.config.LIVE_MODEL_URL == URL and r["state"] == "ready"
    gpu.idle("live", "ended")
    assert r["stop"]
    monkeypatch.setattr(gpu.requests, "post", lambda *a, **kw: NS(status_code=200))
    gpu.poll_worker(r)
    assert gpu.config.LIVE_MODEL_URL == "prior"
    assert client.post(pair, json=body).status_code == 409
    assert not client.get(gpu.PREFIX + "/header").json()


def test_kaggle_sdk_contract_and_quota(client, monkeypatch):
    from kagglesdk.kernels.types.kernels_enums import KernelWorkerStatus
    sent = []
    def save(req):
        sent.append(type(req).to_dict(req))
        return NS(error="", version_number=7)
    hour = timedelta(hours=1)
    data = NS(gpu_quota=NS(total_time_allowed=30*hour, time_used=2*hour, time_reserved=hour),
              quota_refresh_time=datetime(2026, 12, 15))
    api = NS(save_kernel=save, get_accelerator_quota_statistics=lambda: data,
             get_kernel_session_status=lambda req: NS(status=KernelWorkerStatus.RUNNING))
    monkeypatch.setattr(kaggle, "client", lambda: nullcontext(api))
    report = client.get(gpu.PREFIX + "/quota", headers=AUTH).json()
    assert report["available"] == 27*3600 and report["refresh"].endswith("+00:00")
    for role in kaggle.NOTEBOOKS:
        for prepare in (False, True):
            assert kaggle.submit(role, RUN, 60, prepare) == 7
            req = sent[-1]
            assert req["isPrivate"] and req["enableInternet"] and req["enableGpu"]
            assert req["slug"] == "testowner/" + kaggle.slug(role)
            assert req["sessionTimeoutSeconds"] == 3600 and "fake-kaggle-token" not in req["text"]
            assert req.get("kernelExecutionType", "QUICK_SAVE") == ("QUICK_SAVE" if prepare else "SAVE_AND_RUN_ALL")
            assert kaggle.status(role, 7) == "RUNNING"
    url, markers = kaggle.parse_logs("live", "private LIVE_MODEL_URL=" + URL)
    assert url == URL and "private" not in str(markers) and URL not in str(markers)


@pytest.mark.parametrize("provider", ["colab", "kaggle"])
@pytest.mark.parametrize("role", list(kaggle.NOTEBOOKS))
def test_worker_protocol(role, provider):
    nb = json.loads(kaggle.notebook(role, provider, RUN, "https://example.org"))
    code = "".join(nb["cells"][1]["source"])
    if provider == "colab":
        assert "Attach WORKER_TOKEN in Kaggle" not in code
    tree = ast.parse(code)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "worker_proof"]
    assert len(nodes) == 1 and f'DASH_ROLE = "{role}"' in code
    nodes[0].decorator_list = []
    env = dict(hmac=hmac, WORKER_TOKEN="s", TOKEN="s", DASH_ROLE=role,
               DASH_PROVIDER=provider, DASH_RUN=RUN, DASH_URL=URL)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "worker", "exec"), env)
    challenge = "0" * 32
    message = "|".join((provider, role, RUN, URL, challenge))
    assert env["worker_proof"](challenge)["proof"] == hmac.digest(b"s", message.encode(), "sha256").hex()


def test_pause_resume_and_stop(client):
    entered, go, reached = Event(), Event(), Event()
    @control.managed("live")
    def fake(job_id):
        entered.set()
        go.wait(3)
        control.boundary(job_id)
        control.batch(job_id, True)
        reached.set()
        control.command("live", "save-stop")
        with pytest.raises(InterruptedError):
            control.boundary(job_id)
    t = Thread(target=fake, args=("sample",))
    t.start()
    assert entered.wait(2)
    control.command("live", "pause")
    go.set()
    for _ in range(100):
        if control.snapshot("live")["jobs"][0]["state"] == "paused":
            break
        time.sleep(.01)
    assert control.snapshot("live")["jobs"][0]["state"] == "paused"
    assert not reached.is_set()
    control.command("live", "resume")
    t.join(3)
    assert reached.is_set() and not control.busy("live")
    assert control.snapshot("live")["last"]["reused"] == 1


def test_cache_and_wire_format(client):
    from db.job_cancel import model_call
    calls = []
    model = NS(base_url=URL, last_used_remote=True)
    def encode(rows):
        calls.append(rows)
        return np.ones((len(rows), 384), dtype=np.float32)
    for texts in (["A", "B"], ["A", "B"], ["B", "A"]):
        assert model_call("p", model, encode, texts).shape == (2, 384)
    assert len(calls) == 2
    assert cache.lookup("v2c", "absent") is None
    pairs = [["repeat", "two"], ["repeat", "three"], ["three", "two"]]
    packed = _rerank_payload(pairs, 128, True)
    assert [[packed["texts"][i] for i in p] for p in packed["indices"]] == pairs
    assert _rerank_payload(pairs, 128, False)["pairs"] == pairs


def test_v2c_checkpoint_reuses_only_verified_inputs(client, monkeypatch):
    from live_pipline_v2 import ingestion
    cur = NS(execute=lambda *a: None, fetchall=lambda: [])
    monkeypatch.setattr(ingestion, "cursor", lambda engine, dataset: nullcontext(cur))
    monkeypatch.setattr(ingestion, "check_recipe", lambda *a: None)
    calls = []
    def infer(**inputs):
        calls.append(inputs["embedding_texts"])
        ids = inputs["ids"] if len(calls) != 1 else ["wrong"]
        return dict(ids=ids, entities=[[]], vectors=np.ones((1, ingestion.DIM)))
    worker = NS(base_url=URL, process_batch=infer)
    def run(text):
        record = dict(id="1", title="Title", date="2024-01-01T00:00:00Z", text_embed=text)
        return ingestion.infer(None, [record], worker, strict=True)[0]
    with pytest.raises(ValueError, match="order"):
        run("first")
    first, second = run("first"), run("first")
    np.testing.assert_array_equal(first["embedding"], second["embedding"])
    run("edited")
    assert calls == [["first"], ["first"], ["edited"]]
