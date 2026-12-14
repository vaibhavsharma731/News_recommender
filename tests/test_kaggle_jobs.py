"""Offline provider checks. PG integration uses only a newly-created localhost database."""
import base64
import io
import json
import os
import re
import subprocess
import sys
import uuid
import zipfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from api import gpu_routes as gpu, kaggle_jobs as jobs
from api.kaggle_bundle import build
from db import connection as stores, kaggle_queue as queue

AUTH = {"X-Admin-Token": "local-test"}
PREFIX = gpu.PREFIX


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "local-test")
    monkeypatch.setenv("KAGGLE_USERNAME", "example-test")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "placeholder")
    monkeypatch.delenv("NEWSREC_KAGGLE_JOBS", raising=False)
    monkeypatch.setattr(jobs, "_local_power", False)
    monkeypatch.setattr(gpu, "_runs", {})
    monkeypatch.setattr(gpu, "Thread", lambda **kw: type("FakeThread", (), {"start":lambda self: None})())
    monkeypatch.setattr(gpu.config, "REMOTE_MODEL_TOKEN", "secret")
    monkeypatch.setattr(gpu.config, "LIVE_CPU", False)
    app = FastAPI()
    app.include_router(gpu.router)
    with TestClient(app) as test:
        yield test


def test_power_blocks_direct_start_and_spares_colab(client, monkeypatch):
    for route in ("/power", "/jobs", "/jobs/control"):
        assert client.post(PREFIX + route, json={}).status_code == 401
    assert not client.get(PREFIX, headers=AUTH).json()["power"]["enabled"]
    body = dict(role="live", action="start")
    assert client.post(PREFIX, json=body, headers=AUTH).status_code == 409
    assert client.post(PREFIX + "/power", json={"enabled":True}, headers=AUTH).is_success
    assert not gpu._runs
    for role in ("live", "precompute"):
        assert client.post(PREFIX, json=dict(role=role, action="start"), headers=AUTH).is_success
    monkeypatch.setenv("NEWSREC_DASHBOARD_URL", "https://example.org")
    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    assert client.post(PREFIX, json=dict(role="v2c", action="colab"), headers=AUTH).is_success
    assert client.post(PREFIX + "/power", json={"enabled":False}, headers=AUTH).is_success
    assert gpu._runs["live"]["stop"] and gpu._runs["precompute"]["stop"]
    assert not gpu._runs["v2c"]["stop"]


def test_settings_start_is_explicit_and_exclusive(client, monkeypatch):
    monkeypatch.setenv("NEWSREC_KAGGLE_JOBS", "1")
    power = dict(enabled=False, full=True, job=None)
    monkeypatch.setattr(jobs, "status", lambda *args: power)
    monkeypatch.setattr(jobs, "change_power", lambda enabled: power.update(enabled=enabled))
    start = dict(role="live", action="start", enable_power=True)

    monkeypatch.setattr(gpu.config, "REMOTE_MODEL_TOKEN", "")
    assert client.post(PREFIX, json=start, headers=AUTH).status_code == 409
    assert not power["enabled"]
    monkeypatch.setattr(gpu.config, "REMOTE_MODEL_TOKEN", "test")
    power["job"] = dict(confirmed=None)
    assert client.post(PREFIX, json=start, headers=AUTH).status_code == 409
    power["job"] = None
    monkeypatch.setattr(gpu, "_submitting", True)
    assert client.post(PREFIX, json=start, headers=AUTH).status_code == 409
    assert not gpu._runs and not power["enabled"]
    monkeypatch.setattr(gpu, "_submitting", False)
    assert client.post(PREFIX, json=start, headers=AUTH).is_success
    assert power["enabled"] and set(gpu._runs) == {"live"}
    assert client.get(PREFIX + "/header").json()["live"]["state"] == "submitting"
    assert client.post(PREFIX, json=start, headers=AUTH).status_code == 409


def test_setup_copy_never_advertises_a_connection(client):
    assert client.post(PREFIX, json=dict(role="live", action="prepare"), headers=AUTH).is_success
    assert not client.get(PREFIX + "/header").json()


def test_notebooks_only_contain_reviewed_sources(tmp_path):
    for role in gpu.kaggle.NOTEBOOKS:
        nb = json.loads(build(role, "d"*32, role == "precompute"))
        assert nb["metadata"]["kernelspec"]["name"] == "python3"
        code = "".join(nb["cells"][0]["source"])
        assert '"pgvector"' in code
        compile(code, "bootstrap", "exec")
        body = re.search(r"b64decode\('(.+?)'\)", code)[1]
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(body))) as files:
            assert all(p.endswith(".py") and not p.startswith(("/", "..")) for p in files.namelist())
            assert not any(name in files.namelist() for name in ("api/server.py", "api/admin_routes.py"))
            assert b"subprocess.check_call(" not in files.read("model.py")
            assert b"def run_tunnels" not in files.read("model.py")
            assert b"CLOUDFLARED =" not in files.read("model.py")
            for name in files.namelist():
                assert b"KGAT_" not in files.read(name)
                compile(files.read(name), name, "exec")
            files.extractall(tmp_path)
    env = dict(os.environ, PYTHONPATH="", DATABASE_URL="postgresql://localhost/unused", NEWSREC_CACHED_DATABASE_URL="")
    subprocess.run([sys.executable, "-c",
                    "import run; from api.editor_routes import _run_live_csv_worker; "
                    "from live_pipline_v2.build import build_c"],
                   cwd=tmp_path, env=env, check=True, timeout=60)


@pytest.fixture
def postgres(monkeypatch):
    if os.environ.get("NEWSREC_TEST_DISPOSABLE_PG") != "1":
        pytest.skip("Set NEWSREC_TEST_DISPOSABLE_PG=1 to create a disposable localhost database")
    primary = stores.engine
    assert primary.url.host in ("127.0.0.1", "localhost")
    name = "kg_test_" + uuid.uuid4().hex
    with primary.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.exec_driver_sql(f'CREATE DATABASE "{name}"')
    engine = create_engine(primary.url.set(database=name))
    try:
        monkeypatch.setenv("NEWSREC_KAGGLE_JOBS", "1")
        monkeypatch.setenv("NEWSREC_KAGGLE_V2C", "1")
        monkeypatch.setattr(stores, "engine", engine)
        monkeypatch.setattr(stores, "cached_engine", None)
        from sqlalchemy.orm import sessionmaker
        monkeypatch.setattr(stores, "SessionLocal", sessionmaker(bind=engine))
        monkeypatch.setattr(jobs, "monitor", lambda *args: None)
        yield engine
    finally:
        engine.dispose()
        with primary.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql(f'DROP DATABASE "{name}" WITH (FORCE)')


def test_private_cpu_bootstrap_and_safe_error(client, monkeypatch):
    provider = gpu.kaggle
    requests = []
    output = SimpleNamespace(log="private text NEWSREC_MISSING_NEWSREC_KAGGLE_DATABASE_URL")
    fake = SimpleNamespace(
        save_kernel=lambda req: requests.append(req) or SimpleNamespace(error="", version_number=5),
        list_kernel_session_output=lambda req: output)
    monkeypatch.setattr(provider, "client", lambda: nullcontext(fake))
    provider.submit("v2c", "f"*32, 10, job=False, check_only=True)
    req = requests[0]
    assert req.is_private and not req.enable_gpu and not req.machine_shape
    code = "".join(json.loads(req.text)["cells"][0]["source"])
    monkeypatch.setitem(sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=lambda: None))
    with pytest.raises(RuntimeError, match="NEWSREC_MISSING_NEWSREC_KAGGLE_DATABASE_URL"):
        exec(code, {})
    hint = provider.startup_failure("v2c", 5)
    assert "NEWSREC_KAGGLE_DATABASE_URL" in hint and "private text" not in hint
    output.log = "private text"
    assert provider.startup_failure("v2c", 5) is None


def prepare_corpus(engine):
    from live_pipline_v2.ingestion import cursor, recipe
    from live_pipline_v2.storage import init, INDEX
    with cursor(engine) as cur:
        init(cur, recipe())
        cur.execute(INDEX)


def test_check_needs_power_and_never_starts_gpu(client, postgres, monkeypatch):
    from deploy import kaggle_job as runner
    calls = []
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    monkeypatch.setattr(gpu.kaggle, "submit", lambda *a, **kw: calls.append(kw) or 91)
    monkeypatch.setattr(runner, "install", lambda *a: pytest.fail("Installed model packages"))
    monkeypatch.setattr(runner, "serve", lambda *a: pytest.fail("Started a GPU worker"))
    path = PREFIX + "/jobs/check"
    body = dict(role="v2c", generation=0)
    assert client.post(path, json=body).status_code == 401
    assert client.post(path, headers=AUTH, json=body).status_code == 409
    jobs.change_power(True)
    body["generation"] = jobs.status()["generation"]
    key = client.post(path, headers=AUTH, json=body).json()["id"]
    assert calls == [dict(job=False, check_only=True)]
    assert jobs.status()["job"]["check_only"]
    with queue.tx(postgres) as db:
        assert not db.scalar(text("SELECT count(*) FROM public.newsrec_payload"))
        job = queue.latest(db)
    monkeypatch.setattr(gpu.kaggle, "status", lambda *a: "ERROR")
    monkeypatch.setattr(gpu.kaggle, "startup_failure", lambda *a: "Enable the secret")
    assert jobs.reconcile(postgres, job)
    assert jobs.status()["job"]["metrics"]["hint"] == "Enable the secret"
    prepare_corpus(postgres)
    key = client.post(path, headers=AUTH, json=body).json()["id"]
    assert runner.run("v2c", key) == 0
    job = jobs.status()["job"]
    assert job["result"] == "completed" and not job["started"]
    with queue.tx(postgres) as db:
        assert not db.scalar(text("SELECT count(*) FROM live_pipline_v2.articles"))


def test_lifecycle(client, postgres, monkeypatch, tmp_path):
    engine = postgres
    calls = []
    monkeypatch.setattr(gpu.kaggle, "submit", lambda *args, **kw: calls.append(args) or 71)
    def api(path, **kwargs):
        return client.post(PREFIX + path, headers=AUTH, **kwargs)

    def power(enabled):
        assert api("/power", json=dict(enabled=enabled)).is_success
        return client.get(PREFIX, headers=AUTH).json()["power"]

    def upload(generation, raw=b"id,title,date\n1,Article,2026-01-01\n"):
        return api("/jobs", data=dict(role="v2c", generation=generation, batch=16),
                   files={"file": ("article.csv", raw)})

    assert upload(0).status_code == 409
    generation = power(True)["generation"]
    assert "v2c" in client.get(PREFIX, headers=AUTH).json()["power"]["local_targets"]
    assert not calls
    assert upload(generation).status_code == 409  # laptop addresses unreachable from Kaggle
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    for raw in (b"", b"\xFF", b"a,b\n1,2\n", b"id,title\n", b"id,title\n\0"):
        assert upload(generation, raw).status_code == 422
    assert not calls
    key = upload(generation).json()["id"]
    assert len(calls) == 1
    assert upload(generation).status_code == 409
    assert queue.claim(engine, key, "live") is None
    job = queue.claim(engine, key, "v2c")
    assert job["batch"] == 16 and job["version"] == 71
    assert queue.claim(engine, key, "v2c") is None
    queue.download(engine, job, tmp_path / "download.csv")
    assert (tmp_path / "download.csv").read_bytes() == b"id,title,date\n1,Article,2026-01-01\n"
    assert queue.tick(engine, key, dict(phase="Running"), True) == "run"
    for action, expected in (("pause","pause"), ("resume","run")):
        assert api("/jobs/control", json=dict(id=key, action=action)).is_success
        assert queue.tick(engine, key, dict(processed=1), True) == expected
    assert power(False)["job"]["state"] == "stopping"
    assert queue.tick(engine, key, {}, True) == "stop"
    queue.finish(engine, key, "stopped")
    monkeypatch.setattr(gpu.kaggle, "status", lambda *args:"RUNNING")
    assert not jobs.reconcile(engine, dict(job))
    assert client.get(PREFIX + "/header").json() == {"v2c":{"state":"stopping","provider":"kaggle"}}
    monkeypatch.setattr(gpu.kaggle, "status", lambda *args:"COMPLETE")
    assert jobs.reconcile(engine, dict(job))
    assert client.get(PREFIX + "/header").json() == {}
    next_gen = power(True)["generation"]
    assert upload(generation).status_code == 409
    key = upload(next_gen).json()["id"]
    power(False)
    assert queue.claim(engine, key, "v2c") is None
    with engine.connect() as db:
        assert not db.scalar(text("SELECT count(*) FROM public.newsrec_payload"))


def test_worker_claim_and_shutdown(client, postgres, monkeypatch, tmp_path):
    from deploy import kaggle_job as runner
    prepare_corpus(postgres)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    monkeypatch.setattr(gpu.kaggle, "submit", lambda *args, **kwargs: 91)
    jobs.change_power(True)
    generation = jobs.status()["generation"]
    raw = b"id,title,date\n1,Article,2026-01-01\n"

    def upload():
        response = client.post(PREFIX + "/jobs", headers=AUTH,
            data=dict(role="v2c", generation=generation, batch=32), files={"file":("articles.csv", raw)})
        assert response.is_success, response.text
        return response.json()["id"]

    calls = []
    monkeypatch.setattr(runner, "install", lambda role, stop: calls.append("install"))
    monkeypatch.setattr(runner, "serve", lambda role: calls.append(role))

    def compute(job, path, metrics, *, checkpoints):
        assert checkpoints is False  # Manual direct jobs keep the existing spool.
        assert path.read_bytes() == raw and job["batch"] == 32
        metrics.update(processed=1)
        return "completed"

    monkeypatch.setattr(runner, "execute", compute)
    key = upload()
    assert runner.run("v2c", key) == 0
    job = jobs.status()["job"]
    assert job["metrics"]["processed"] == 1
    assert job["state"] == "releasing" and job["result"] == "completed"
    assert job["created"] <= job["claimed"] <= job["started"] <= job["finished"]
    queue.finish(postgres, key, "completed", provider="COMPLETE")
    key = upload()
    jobs.change_power(False)
    assert runner.run("v2c", key) == 0
    assert calls == ["install", "v2c"]


def test_uncertain_submission_cannot_retry_or_claim(client, postgres, monkeypatch):
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    def timeout(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(gpu.kaggle, "submit", timeout)
    jobs.change_power(True)
    options = dict(headers=AUTH, data=dict(role="v2c", generation=jobs.status()["generation"]),
                   files={"file":("articles.csv", b"id,title\n1,Article\n")})
    assert client.post(PREFIX + "/jobs", **options).status_code == 502
    job = jobs.status()["job"]
    assert not job["version"] and job["command"] == "stop"
    assert queue.claim(postgres, job["id"], "v2c") is None
    assert client.post(PREFIX + "/jobs", **options).status_code == 409
    assert client.post(PREFIX + "/jobs/control", headers=AUTH,
                       json=dict(id=job["id"], action="confirm-ended")).status_code == 409


@pytest.mark.parametrize("role", ["live", "precompute"])
def test_pipeline_in_disposable_probe(role, monkeypatch, tmp_path):
    """Exercise admission, worker and real publication in a dedicated probe with stand-in models."""
    name = os.getenv("DB_TEST_NAME", "")
    if not re.fullmatch("newsrec_probe_[0-9a-f]{12}", name):
        pytest.skip("Needs an initialized disposable probe as in test_v2c_studio")
    engine = stores.engine
    assert engine.url.host in ("localhost", "127.0.0.1") and engine.url.database == name
    assert stores.cached_engine is None
    import config
    import numpy as np
    from fastapi import UploadFile
    from api import editor_routes
    from db import pipeline
    from db.dataset_repository import DatasetRepository
    from deploy import kaggle_job as runner
    from src import data_loader

    class Encoder:
        device = "cpu"

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)

    class Ranker:
        model = Encoder()

        def score_pairs(self, source, candidates, **kwargs):
            return [.8] * len(candidates)

        def score_pair_batch(self, pairs, **kwargs):
            return [.8] * len(pairs)

    monkeypatch.setenv("NEWSREC_KAGGLE_JOBS", "1")
    monkeypatch.setattr(config, "KAGGLE_CHILD", True)
    monkeypatch.setattr(config, "LIVE_ENTITY_EXTRACTION_ENABLED", False)
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    monkeypatch.setattr(jobs, "monitor", lambda *a: None)
    monkeypatch.setattr(gpu.kaggle, "configured", lambda: True)
    monkeypatch.setattr(gpu.kaggle, "submit", lambda *a, **kw: 98)
    monkeypatch.setattr(gpu.kaggle, "status", lambda *a: "COMPLETE")
    monkeypatch.setattr(runner, "install", lambda *args: None)
    monkeypatch.setattr(runner, "serve", lambda _: None)
    monkeypatch.setattr(pipeline, "get_embedder", lambda **kw: Encoder())
    monkeypatch.setattr(editor_routes, "get_embedder", lambda **kw: Encoder())
    monkeypatch.setattr(pipeline, "Reranker", Ranker)
    monkeypatch.setattr(data_loader, "get_embedder_tokenizer", lambda: object())
    monkeypatch.setattr(data_loader, "build_sentence_budgeted_texts",
                        lambda titles, *a, **kw: (titles, [8]*len(titles), [False]*len(titles)))
    monkeypatch.chdir(tmp_path)
    with stores.SessionLocal() as db:
        ds = DatasetRepository.create_dataset(db, "Probe " + role, pipeline_type="cached" if role == "precompute" else "live")
    raw = (b"id,title,description,body,section,date\n"
           b"1,Delhi rail station,Delhi rail expansion,New station at Delhi,india,2026-01-01\n"
           b"2,Delhi rail extension,Delhi rail update,Delhi rail line project,india,2026-01-02\n")
    jobs.change_power(True)
    key = jobs.submit(role, ds["id"], 16, 60, jobs.status()["generation"],
                      UploadFile(filename="news.csv", file=io.BytesIO(raw)))["id"]
    assert runner.run(role, key) == 0, jobs.status()["job"]["metrics"]
    job = jobs.status()["job"]
    assert job["result"] == "completed" and job["metrics"]["processed"] == 2
    with queue.tx(engine) as db:
        record = queue.latest(db)
    assert jobs.reconcile(engine, record)
    assert jobs.status()["job"]["confirmed"]
    jobs.change_power(False)
    stores.reset_search_path()
