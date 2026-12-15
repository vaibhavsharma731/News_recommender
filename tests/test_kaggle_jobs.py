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
    # Earlier fixtures can import this alias while stores uses their temporary DB.
    monkeypatch.setattr(pipeline, "SessionLocal", stores.SessionLocal)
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

def test_worker_b_uses_own_private_gpu_notebook(client, monkeypatch):
    requests = []
    provider = gpu.kaggle
    fake = SimpleNamespace(save_kernel=lambda req: requests.append(req) or
                           SimpleNamespace(error="", version_number=8))
    monkeypatch.setattr(provider, "client", lambda: nullcontext(fake))
    provider.submit("v2c", "a"*32, 30, job=False, worker="b", relay=("https://example.org/relay-b", "x"*64))
    req = requests[0]
    assert req.is_private and req.enable_gpu
    assert req.slug == "example-test/newsrec-live-v2c-b"
    assert req.new_title == "NewsRec Live V2C B"
    assert provider.version_request(SimpleNamespace, "v2c", 8, "b").kernel_slug == req.slug.split("/")[1]
    assert provider.slug("v2c") == "newsrec-live-v2c"


@pytest.fixture()
def dual(client, postgres, monkeypatch):
    prepare_corpus(postgres)
    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_RELAY", "1")
    monkeypatch.delenv("NEWSREC_KAGGLE_V2C_DIRECT", raising=False)
    monkeypatch.setenv("NEWSREC_DASHBOARD_URL", "https://example.org")
    submissions = {}

    def submit(role, run, minutes, **options):
        url, key = options["relay"]
        submissions[options.get("worker", "a")] = (url, {"X-NewsRec-Run":run, "X-NewsRec-Key":key})
        return 13

    monkeypatch.setattr(jobs.kaggle, "submit", submit)
    for worker in queue.WORKERS:
        assert client.post(PREFIX + "/power", headers=AUTH, json=dict(worker=worker, enabled=True)).is_success

    def upload(worker, rows, generation=1, role="v2c", transport="auto"):
        return client.post(PREFIX + "/jobs", headers=AUTH,
            data=dict(worker=worker, role=role, dataset="v2c", batch=512, generation=generation, transport=transport),
            files={"file": ("x.csv", ("articleId,title\n" + rows).encode())})

    return upload, submissions


@pytest.mark.parametrize("worker,age,allowed", [("a", 65, True), ("a", 121, False), ("b", 31, False)])
def test_queue_deadline(client, postgres, dual, monkeypatch, worker, age, allowed):
    upload, sessions = dual
    assert upload(worker, "007,Story\n").is_success
    url, headers = sessions[worker]
    with queue.tx(postgres) as db:
        db.execute(queue.sql_for(worker)("UPDATE public.newsrec_runs SET created=now()-make_interval(mins=>:age)"),
                   dict(age=age))
        job = queue.latest(db, worker)
    monkeypatch.setattr(jobs.kaggle, "status", lambda *args, **kwargs: "QUEUED")
    assert not jobs.reconcile(postgres, job)
    assert client.post(url + "/claim", headers=headers).is_success == allowed
    with queue.tx(postgres) as db:
        assert queue.latest(db, worker)["command"] == ("run" if allowed else "stop")
        if not allowed:
            assert not db.scalar(queue.sql_for(worker)("SELECT count(*) FROM public.newsrec_payload"))


def test_dual_controls_and_reservations(client, postgres, dual, monkeypatch):
    upload, sessions = dual
    assert upload("b", "007,An article\n", role="live").status_code == 409
    assert upload("c", "007,An article\n").status_code == 422
    assert upload("a", "007,One\n007,Two\n").status_code == 422
    assert upload("a", "007,First story\n").is_success
    assert upload("b", "008,Second story\n 007 ,Updated\n").status_code == 409
    assert set(sessions) == {"a"}
    assert upload("b", "008,Second story\n").is_success
    url_a, a = sessions["a"]
    url_b, b = sessions["b"]
    assert url_b.endswith("/v2c-relay-b") and url_a.endswith("/v2c-relay")
    assert client.post(url_a+"/claim", headers=b).status_code == 403
    assert client.post(url_b+"/claim", headers=a).status_code == 403
    for url, headers in sessions.values():
        assert client.post(url+"/claim", headers=headers).is_success
        assert client.post(url+"/tick", headers=headers, json=dict(running=True)).json()["action"] == "run"
    assert set(client.get(PREFIX+"/header?activity=true").json()["workers"]) == {"v2c","v2c_b"}
    activity, unknown = gpu.activity_snapshot()
    assert not unknown and activity["v2c"]["kaggle_b"]["state"] == "running"
    command = dict(worker="b", id=b["X-NewsRec-Run"], action="pause")
    assert client.post(PREFIX+"/jobs/control", headers=AUTH, json=command).is_success
    assert jobs.status()["job"]["command"] == "run"
    assert jobs.status()["secondary"]["job"]["command"] == "pause"
    assert client.post(PREFIX+"/power", headers=AUTH, json=dict(worker="b", enabled=False)).is_success
    assert client.post(url_b+"/csv", headers=b).status_code == 403
    assert b"First story" in client.post(url_a+"/csv", headers=a).content
    assert jobs.status()["enabled"] and not jobs.status()["secondary"]["enabled"]
    assert client.post(PREFIX+"/power", headers=AUTH, json=dict(enabled=False)).is_success
    assert client.post(url_a+"/csv", headers=a).status_code == 403
    versions = []
    monkeypatch.setattr(jobs.kaggle, "status", lambda *args, worker="a": versions.append(worker) or "CANCELED")
    for worker in queue.WORKERS:
        with queue.tx(postgres) as db:
            job = queue.latest(db, worker)
        assert job["command"] == "stop" and jobs.reconcile(postgres, job)
    assert versions == ["a", "b"]
    with queue.tx(postgres) as db:
        assert not db.scalar(text("SELECT count(*) FROM public.newsrec_reservations"))
    jobs.change_power(True, "b")
    assert upload("b", "007,New file\n").status_code == 409


def test_direct_a_and_relay_b(client, postgres, dual, monkeypatch):
    from api import v2c_direct
    upload, sessions = dual
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_DIRECT", "1")
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    monkeypatch.setattr(v2c_direct, "prepare", lambda engine, worker: None)
    assert upload("a", "1,First\n").is_success
    assert upload("b", "2,Second\n").is_success
    assert sessions["a"][0].endswith("/v2c-direct")
    url, headers = sessions["b"]
    assert client.post(url+"/claim", headers=headers).is_success
    jobs.change_power(False, "b")
    assert jobs.status()["job"]["command"] == "run"


def test_same_corpus_concurrent_publications(client, postgres, dual, monkeypatch):
    import hashlib
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timezone
    from threading import Barrier, Lock
    from api import v2c_relay
    from live_pipline_v2.build import recipe, serialize_row
    from live_pipline_v2.ingestion import cursor

    upload, sessions = dual
    payloads = []
    for worker in queue.WORKERS:
        assert upload(worker, f"{worker},News {worker}\n").is_success
        url, headers = sessions[worker]
        assert client.post(url+"/claim", headers=headers).is_success
        assert client.post(url+"/tick", headers=headers, json=dict(running=True)).is_success
        row = dict(id=worker, title="News "+worker, date=datetime(2025,1,1,tzinfo=timezone.utc),
                   input_hash="a"*64, embedding=np.ones(384))
        raw = serialize_row(row).encode()
        assert client.post(url+"/block", headers=headers, content=raw).is_success
        payloads.append((url, headers, dict(parts=1, input=1, staged=1, recipe=recipe(),
                                           digest=hashlib.sha256(raw).hexdigest())))

    barrier = Barrier(2, timeout=10)
    original = v2c_relay.publication_lock
    rebuilding = Lock()
    rebuild = v2c_relay.rebuild

    def synchronized(cur, running):
        barrier.wait()
        original(cur, running)

    def exclusive(cur, mode):
        assert rebuilding.acquire(blocking=False)
        try:
            return rebuild(cur, mode)
        finally:
            rebuilding.release()

    def finish(args):
        url, headers, body = args
        return client.post(url+"/publish", headers=headers, json=body)

    monkeypatch.setattr(v2c_relay, "publication_lock", synchronized)
    monkeypatch.setattr(v2c_relay, "rebuild", exclusive)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(finish, payloads))
    assert [r.status_code for r in results] == [200, 200], [r.text for r in results]
    with cursor(postgres) as cur:
        cur.execute("SELECT id FROM live_pipline_v2.articles ORDER BY id")
        assert cur.fetchall() == [("a",), ("b",)]
    status = jobs.status()
    assert status["job"]["result"] == status["secondary"]["job"]["result"] == "completed"


def test_relay_cannot_publish_another_workers_article(client, postgres, dual):
    import hashlib
    import numpy as np
    from datetime import datetime, timezone
    from live_pipline_v2.build import recipe, serialize_row

    upload, sessions = dual
    assert upload("a", "1,First story\n").is_success
    assert upload("b", "2,Other story\n").is_success
    url, headers = sessions["b"]
    assert client.post(url+"/claim", headers=headers).is_success
    assert client.post(url+"/tick", headers=headers, json=dict(running=True)).is_success
    raw = serialize_row(dict(id="1", title="Unexpected", date=datetime(2025,1,1,tzinfo=timezone.utc),
                             input_hash="a"*64, embedding=np.ones(384))).encode()
    assert client.post(url+"/block", headers=headers, content=raw).is_success
    body = dict(parts=1, input=1, staged=1, recipe=recipe(), digest=hashlib.sha256(raw).hexdigest())
    assert client.post(url+"/publish", headers=headers, json=body).status_code == 409
    with queue.tx(postgres) as db:
        assert db.scalar(text("SELECT count(*) FROM live_pipline_v2.articles")) == 0


@pytest.mark.parametrize("slot", ["a", "b"])
def test_select_relay_and_cancel_before_install(client, postgres, dual, monkeypatch, slot):
    upload, sessions = dual
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_DIRECT", "1")
    if slot == "b":
        assert upload(slot, "1,First\n", transport="direct").status_code == 409
    assert upload(slot, "1,First\n", transport="relay").is_success
    url, headers = sessions[slot]
    route = url.split("/v2c-")[1]
    assert route == ("relay-b" if slot == "b" else "relay")
    ready = PREFIX + "/jobs/v2c-ready"
    headers["X-NewsRec-Route"] = route
    assert client.post(ready, headers=headers).is_success
    assert client.post(ready, headers={**headers, "X-NewsRec-Route": route.replace("relay", "direct")}).status_code == 403
    command = dict(worker=slot, id=headers["X-NewsRec-Run"], action="stop")
    for _ in range(2):
        assert client.post(PREFIX+"/jobs/control", headers=AUTH, json=command).is_success
    assert client.post(ready, headers=headers).status_code == 403
    assert client.post(url+"/claim", headers=headers).status_code == 403
    for status, released in (("QUEUED", False), ("CANCEL_REQUESTED", False), ("CANCEL_ACKNOWLEDGED", True)):
        def verify(role, version, worker="a"):
            assert (role, version, worker) == ("v2c", 13, slot)
            return status
        monkeypatch.setattr(jobs.kaggle, "status", verify)
        response = client.post(PREFIX+"/jobs/control", headers=AUTH, json={**command, "action": "refresh"})
        assert response.json() == {"released": released}
    with queue.tx(postgres) as db:
        job = queue.latest(db, slot)
        assert job["transport"] == "relay" and job["result"] == "stopped" and job["confirmed"]


def test_stop_racing_with_provider_status(client, postgres, dual, monkeypatch):
    upload, sessions = dual
    assert upload("b", "1,First\n", transport="relay").is_success
    with queue.tx(postgres) as db:
        snapshot = queue.latest(db, "b")
    queue.command(postgres, snapshot["id"], "stop", worker="b")
    monkeypatch.setattr(jobs.kaggle, "status", lambda *args, **kwargs: "CANCEL_ACKNOWLEDGED")
    assert jobs.reconcile(postgres, snapshot)
    with queue.tx(postgres) as db:
        final = queue.latest(db, "b")
    assert final["confirmed"] and final["result"] == "stopped" and not final["metrics"]


def test_parallel_direct_writer_isolation(client, postgres, dual, monkeypatch, tmp_path):
    from pathlib import Path
    from api import v2c_direct as direct
    from deploy.rds.worker_b import setup_sql
    from deploy import kaggle_job as runner

    upload, sessions = dual
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_DIRECT", "1")
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_SG", "sg-0123456789abcdef0")
    monkeypatch.setattr(direct, "validate_target", lambda u: None)
    monkeypatch.setattr(jobs, "reachable", lambda u: True)
    rules = []
    monkeypatch.setattr(direct, "ingress", lambda row, allow: rules.append((row["ip"], allow)))
    template = Path(direct.__file__).resolve().parents[1] / "deploy/rds/setup_v2c_writer.sql"
    with postgres.begin() as db:
        for worker in queue.WORKERS:
            assert not db.scalar(text("SELECT 1 FROM pg_roles WHERE rolname=:name"),
                                 dict(name=direct.writer(postgres, worker)))
        with db.connection.cursor() as cur:
            cur.execute(template.read_text(encoding="utf-8"))
            cur.execute(setup_sql())
    connections, keys = {}, {}
    try:
        assert jobs.status()["secondary"]["v2c_direct"]
        for slot in queue.WORKERS:
            assert upload(slot, f"{slot},First\n", transport="direct").is_success
            url, headers = sessions[slot]
            assert url.endswith("v2c-direct" + ("-b" if slot == "b" else ""))
            keys[slot] = headers["X-NewsRec-Run"]
            headers["X-NewsRec-Address"] = "8.8.8.8"
            assert client.post(PREFIX+"/jobs/v2c-ready", headers={
                **headers, "X-NewsRec-Route": url.split("/v2c-")[1]}).is_success
            response = client.post(url, headers=headers)
            assert response.is_success, response.status_code
            assert response.json()["checkpoints"]
            db = connections[slot] = create_engine(response.json()["url"])
            assert db.url.username == direct.writer(postgres, slot)
            with db.begin() as conn:
                peer = queue.scoped("public.newsrec_payload", "b" if slot == "a" else "a")
                assert not conn.scalar(text("SELECT has_table_privilege(:peer,'SELECT')"), dict(peer=peer))
            runner.check_v2c(db, checkpoints=True, worker=slot)
            job = queue.claim(db, keys[slot], "v2c", slot)
            path = tmp_path / (slot + ".csv")
            queue.download(db, job, path, slot)
            assert path.read_text().endswith(f"{slot},First\n")
            assert queue.tick(db, keys[slot], {}, True, slot) == "run"
        assert rules == [("8.8.8.8", True)]
        assert client.post(PREFIX+"/jobs/control", headers=AUTH, json=dict(
            worker="b", id=keys["b"], action="stop")).is_success
        assert queue.tick(connections["a"], keys["a"], {}, True) == "run"
        with postgres.begin() as db:
            assert not db.scalar(text("SELECT rolcanlogin FROM pg_roles WHERE rolname=:name"),
                                 dict(name=direct.writer(postgres, "b")))
        assert len(rules) == 1
        jobs.change_power(False)
        assert rules[-1] == ("8.8.8.8", False)
    finally:
        for db in connections.values():
            db.dispose()
        jobs.change_power(False)
        for slot, key in keys.items():
            queue.finish(postgres, key, "stopped", provider="CANCEL_ACKNOWLEDGED", worker=slot)
        with postgres.begin() as db:
            for slot in queue.WORKERS:
                name = direct.writer(postgres, slot)
                db.exec_driver_sql(f"DROP OWNED BY {name}")
                db.exec_driver_sql(f"DROP ROLE {name}")
            db.exec_driver_sql("DROP FUNCTION newsrec_v2c_admin.rotate_writer_b(text,timestamptz)")


@pytest.mark.parametrize("provider", ["kaggle", "colab"])
def test_manual_model_url(client, monkeypatch, provider):
    import hmac
    from live_pipline_v2 import ingestion
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    monkeypatch.setenv("NEWSREC_V2C_WORKER_URL", "prior")
    monkeypatch.setattr(gpu, "_manual", {})
    path = PREFIX + "/manual"
    body = dict(provider=provider, role="v2c", url="https://sample.trycloudflare.com")
    assert client.post(path, json=body).status_code == 401
    assert client.post(path, headers=AUTH, json=dict(role="v2c", url="https://invalid.example")).status_code == 422
    def proof(url, params, **kwargs):
        assert kwargs["allow_redirects"] is False
        message = provider + "|v2c||" + body["url"] + "|" + params["challenge"]
        return SimpleNamespace(status_code=200, json=lambda:dict(
            proof=hmac.digest(b"secret", message.encode(), "sha256").hex()))
    monkeypatch.setattr(gpu.requests, "get", proof)
    monkeypatch.setattr(ingestion, "verify_worker", lambda worker: dict(v2c_version=1))
    assert client.post(path, headers=AUTH, json={**body, "provider": "colab" if provider == "kaggle" else "kaggle"}).status_code == 422
    assert client.post(path, headers=AUTH, json=body).is_success
    assert gpu._manual["v2c"]["provider"] == provider
    assert gpu.os.environ["NEWSREC_V2C_WORKER_URL"] == body["url"]
    header = client.get(PREFIX + "/header").json()
    assert header["v2c"] == {"provider": provider, "state": "ready"}
    dash = client.get(PREFIX, headers=AUTH).json()
    assert dash["roles"]["v2c"]["notebook_paths"]["kaggle"] == "deploy/live_v2c/kaggle_live_v2c.ipynb"
    assert dash["roles"]["v2c"]["notebook_paths"]["colab"] == "deploy/live_v2c/colab_live_v2c.ipynb"
    other = "colab" if provider == "kaggle" else "kaggle"
    assert client.post(path, headers=AUTH, json=dict(role="v2c", provider=other)).status_code == 409
    assert client.post(path, headers=AUTH, json=dict(role="v2c", provider=provider)).is_success
    assert gpu.os.environ["NEWSREC_V2C_WORKER_URL"] == "prior"
    monkeypatch.setenv("RENDER", "true")
    assert client.post(path, headers=AUTH, json=body).status_code == 403


@pytest.mark.parametrize("wait", [29, 30, 120, 240, 241])
def test_csv_pickup_limit(client, monkeypatch, wait):
    calls = []
    monkeypatch.setattr(gpu, "_submit", lambda *args: calls.append(args) or {})
    response = client.post(PREFIX + "/jobs", headers=AUTH,
                           data={"role": "v2c", "generation": 1, "worker": "b",
                                 "minutes": 60, "queue_minutes": wait},
                           files={"file": ("items.csv", b"title\nExample")})
    if 30 <= wait <= 240:
        assert response.is_success
        assert calls[0][3] == 60 and calls[0][-1] == wait
    else:
        assert response.status_code == 422 and not calls


@pytest.mark.parametrize("end", ["stop", "expired", "completed", "lost"])
def test_colab_direct_import(client, postgres, dual, monkeypatch, end):
    from api import v2c_direct
    upload, sessions = dual
    assert upload("a", "1,First\n", transport="colab").status_code == 409
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_DIRECT", "1")
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    monkeypatch.setattr(v2c_direct, "prepare", lambda engine, worker: None)
    cleaned = []
    monkeypatch.setattr(v2c_direct, "cleanup", lambda engine, run, worker: cleaned.append(run))
    assert upload("b", "1,First\n", transport="colab").status_code == 409
    response = upload("a", "1,First\n", transport="colab")
    assert response.is_success and not sessions
    data = response.json()
    key = data["id"]
    assert response.headers["cache-control"] == "no-store"
    assert data["pickup_code"] not in data["notebook"]
    cells = json.loads(data["notebook"])["cells"]
    for cell in cells[1:]:
        compile("".join(cell["source"]), "import.py", "exec")
    assert "kaggle_secrets" not in data["notebook"]
    job = jobs.status()["job"]
    assert job["transport"] == "colab" and job["batch"] == 64 and not job["notebook"]
    assert not jobs.reconcile(postgres, job)
    if end == "stop":
        queue.command(postgres, key, "stop")
    elif end == "expired":
        with postgres.begin() as db:
            db.execute(text("UPDATE public.newsrec_runs SET created=now()-interval '5 hours'"))
    else:
        assert queue.claim(postgres, key, "v2c")
        if end == "lost":
            with postgres.begin() as db:
                db.execute(text("UPDATE public.newsrec_runs SET heartbeat=now()-interval '5 minutes'"))
        else:
            queue.finish(postgres, key, "completed", {"processed": 1})
    assert jobs.reconcile(postgres, job)
    final = jobs.status()["job"]
    assert cleaned == [key] and final["confirmed"]
    assert final["result"] == {"stop":"stopped", "completed":"completed"}.get(end, "failed")
