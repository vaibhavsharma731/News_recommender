import json
import os
import re
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deploy.build_kaggle_v2c import TARGET, notebook
from live_pipline_v2 import build, studio
from live_pipline_v2.ingestion import cursor
from live_pipline_v2.storage import web_url


def test_anchor_pool_samples_filtered_ids_without_pagination(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    cur = Mock(description=[SimpleNamespace(name="id")])
    cur.fetchall.return_value = [(str(i),) for i in range(40)]
    monkeypatch.setattr(studio, "snapshot", lambda cursor: {"ready": True})
    result = studio.search(cur, "match", None, "", 40, "Sports", None, None,
                           True, False, "", pool=True)
    sql, params = cur.execute.call_args.args
    assert "random()" in sql and params["limit"] == 40
    assert params["section"] == "Sports" and params["grouped"] and params["q"] == "match"
    assert len(result["articles"]) == 40 and not result["more"]


def test_notebook_matches_live_source():
    artifact = json.loads(TARGET.read_text(encoding="utf8"))
    assert artifact == notebook()
    code = "".join(artifact["cells"][1]["source"])
    assert code.index("if not TOKEN:") < code.index("def run_tunnels")
    assert '"v2c_version": 1' in code and 'payload["ids"] = req.ids' in code
    assert '"sentencepiece"' in code and "return m.inference(" in code


def test_hosted_catalog_deadlines_do_not_extend_live_ranking(monkeypatch):
    from live_pipline_v2 import routes

    budgets = {}

    def record(op, args, start, dataset, deadline):
        budgets[op] = deadline - start
        return {"results": [], "timing_ms": {}}

    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    monkeypatch.setattr(studio, "engine", object())
    monkeypatch.setattr(studio, "read", record)
    app = FastAPI()
    app.include_router(studio.router)
    with TestClient(app) as client:
        for path in ("status", "articles", "filters", "recommend?article_id=1"):
            assert client.get("/api/v2c/" + path).status_code == 200
    for op in (studio.snapshot, studio.search, studio.sections):
        assert budgets[op] == pytest.approx(studio.CATALOG_SECONDS, abs=.01)
    assert budgets[studio.lookup] == pytest.approx(routes.LOOKUP_SECONDS, abs=.01)
    assert routes.LOOKUP_SECONDS < .5 < studio.CATALOG_SECONDS
    with TestClient(app) as client:
        assert client.get("/api/v2c/recommend?article_id=1&archive_wait=true").status_code == 200
        assert budgets[studio.lookup] == pytest.approx(studio.ARCHIVE_SECONDS, abs=.01)
        assert client.get("/api/v2c/recommend?article_id=1").status_code == 200
        assert budgets[studio.lookup] == pytest.approx(routes.LOOKUP_SECONDS, abs=.01)


@pytest.mark.parametrize("url", ["javascript:alert(1)", "https://x@host", "data:text/plain,foo",
                                "https://[invalid", "//local", "http://host/a b"])
def test_bad_images(url):
    assert not web_url(url)


CSV = """articleId,title,description,postPublishDate,articleFeaturedImage,section
001,Chennai council approves road repair funding,District work,2025-03-05T10:00:00Z,https://example.com/a.jpg,City
002,Chennai council debates road repair funding,District work,2025-03-05T10:00:00Z,https://example.com/b.jpg,City
"""


class Worker:
    calls = 0
    bad = False

    def process_batch(self, ids, embedding_texts, entity_texts):
        self.calls += 1
        assert len(ids) == len(embedding_texts) == len(entity_texts)
        return {"vectors": np.ones((len(ids), 384)), "ids": None if self.bad else ids,
                "entities": [[{"label": "district", "surface": "Chennai"}] for i in ids]}

    def close(self):
        pass


@pytest.fixture()
def local(monkeypatch):
    from db.connection import engine
    from src import data_loader

    name = os.environ.get("DB_TEST_NAME")
    if not name:
        pytest.skip("Requires a dedicated loopback probe database")
    assert re.fullmatch(r"newsrec_probe_[0-9a-f]{12}", name)
    assert engine.url.database == name and engine.url.host in studio.LOCAL
    with cursor(engine) as cur:
        cur.execute("SELECT current_database(), to_regnamespace('live_pipline_v2')")
        current, prior = cur.fetchone()
        assert current == name
        if prior:
            cur.execute("ALTER SCHEMA live_pipline_v2 RENAME TO v2_preserved_for_test")
    worker = Worker()
    monkeypatch.setattr(build, "connect", lambda: worker)
    monkeypatch.setattr(build, "verify_worker", lambda w: {"v2c_version": 1})
    monkeypatch.setattr(data_loader, "get_embedder_tokenizer", lambda: object())
    monkeypatch.setattr(data_loader, "build_sentence_budgeted_texts",
                        lambda titles, *a, **k: (titles, [8]*len(titles), [False]*len(titles)))
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("NEWSREC_V2C_COMPUTE", "1")
    app = FastAPI()
    app.include_router(studio.router)
    try:
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1234)) as client:
            yield engine, client, worker
    finally:
        with cursor(engine) as cur:
            cur.execute("DROP SCHEMA IF EXISTS live_pipline_v2 CASCADE")
            if prior:
                cur.execute("ALTER SCHEMA v2_preserved_for_test RENAME TO live_pipline_v2")


def test_kaggle_relay_roundtrip_and_revocation(local, monkeypatch, tmp_path):
    import sys
    from api import gpu_routes as gpu, kaggle_jobs as jobs, v2c_relay
    from db import kaggle_queue as queue
    from deploy import kaggle_job as runner, kaggle_relay
    from live_pipline_v2.storage import init, INDEX

    engine, _, worker = local
    with cursor(engine) as cur:
        init(cur, build.recipe())
        cur.execute(INDEX)
    for name in ("NEWSREC_KAGGLE_JOBS", "NEWSREC_KAGGLE_V2C", "NEWSREC_V2C_ENABLED", "RENDER"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://relay.example")
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_RELAY", "1")
    monkeypatch.delenv("NEWSREC_DASHBOARD_URL", raising=False)
    monkeypatch.setattr(jobs, "monitor", lambda *a: None)
    monkeypatch.setattr(jobs.kaggle, "configured", lambda: True)
    monkeypatch.setattr(jobs.kaggle, "owner", lambda: "test")
    options = {}
    monkeypatch.setattr(jobs.kaggle, "submit", lambda *a, **kw: options.update(kw) or 7)
    monkeypatch.setattr(runner, "install", lambda *a: None)
    monkeypatch.setattr(runner, "serve", lambda *a: None)
    monkeypatch.setitem(sys.modules, "kaggle_relay", kaggle_relay)
    monkeypatch.chdir(tmp_path)
    app = FastAPI()
    app.include_router(gpu.router)
    api = TestClient(app)
    jobs.change_power(True)
    generation = jobs.status()["generation"]
    assert jobs.status()["v2c_relay"]
    assert api.post(gpu.PREFIX + "/jobs/v2c-relay/claim").status_code == 401

    def submit(csv=None):
        import io
        from fastapi import UploadFile
        upload = UploadFile(io.BytesIO(csv.encode()), filename="a.csv") if csv else None
        key = jobs.submit("v2c", "v2c", 1, 15, generation, upload)["id"]
        url, token = options["relay"]
        assert url.startswith("https://relay.example/") and token not in str(jobs.status())
        assert options["check_only"] == (csv is None)
        wrong = {"X-NewsRec-Run": key, "X-NewsRec-Key": "0" * 64}
        assert api.post(url + "/claim", headers=wrong).status_code == 403
        monkeypatch.setenv("NEWSREC_RELAY_URL", url)
        monkeypatch.setenv("NEWSREC_RELAY_KEY", token)
        return key

    def post(url, *, data, timeout, allow_redirects, **kw):
        assert not allow_redirects and url.startswith("https://relay.example/")
        return api.post(url, content=data, **kw)

    monkeypatch.setattr(kaggle_relay.requests, "post", post)
    for csv, changed in ((None, None), (CSV, 2), (CSV, 0)):
        key = submit(csv)
        assert runner.run("v2c", key) == 0, jobs.status()["job"]["metrics"]
        job = jobs.status()["job"]
        assert job["result"] == "completed" and job["metrics"].get("changed") == changed
        assert worker.calls == (2 if csv else 0)
        with cursor(engine) as cur:
            cur.execute("SELECT count(*) FROM public.newsrec_payload")
            assert cur.fetchone()[0] == 0
        queue.finish(engine, key, "completed", provider="COMPLETE")

    def interrupt(cur, mode):
        jobs.change_power(False)
        return {}

    monkeypatch.setattr(v2c_relay, "rebuild", interrupt)
    key = submit(CSV.replace("Chennai", "Delhi"))
    assert runner.run("v2c", key) != 0
    url, token = options["relay"]
    headers = {"X-NewsRec-Run": key, "X-NewsRec-Key": token}
    assert api.post(url + "/csv", headers=headers).status_code == 403
    with cursor(engine) as cur:
        cur.execute("SELECT title FROM live_pipline_v2.articles")
        assert all("Chennai" in title for title, in cur.fetchall())
    queue.finish(engine, key, "stopped", provider="COMPLETE")


def test_managed_direct_writer(local, monkeypatch, tmp_path):
    import io
    from pathlib import Path
    import config
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "KAGGLE_CHILD", True)
    from fastapi import UploadFile
    from sqlalchemy import create_engine
    from api import gpu_routes as gpu, kaggle_jobs as jobs, v2c_direct as direct
    from db import connection, kaggle_queue as queue
    from deploy import kaggle_job as runner
    from live_pipline_v2.storage import init, INDEX

    engine, _, worker = local
    name = direct.writer(engine)
    with cursor(engine) as cur:
        init(cur, build.recipe())
        cur.execute(INDEX)
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (name,))
        assert cur.fetchone() is None
    jobs.database()
    with cursor(engine) as cur:
        setup = Path(direct.__file__).resolve().parents[1] / "deploy/rds/setup_v2c_writer.sql"
        cur.execute(setup.read_text(encoding="utf-8"))
    from live_pipline_v2.datasets import register
    with cursor(engine, "direct_test") as cur:
        assert register(cur, "direct_test", "Direct test", "")
        init(cur, build.recipe())
        cur.execute(INDEX)
    for flag in ("NEWSREC_KAGGLE_JOBS", "NEWSREC_KAGGLE_V2C", "NEWSREC_V2C_ENABLED",
                 "NEWSREC_KAGGLE_V2C_DIRECT"):
        monkeypatch.setenv(flag, "1")
    monkeypatch.setenv("NEWSREC_DASHBOARD_URL", "https://direct.example")
    monkeypatch.setenv("NEWSREC_KAGGLE_V2C_SG", "sg-0123456789abcdef0")
    monkeypatch.setattr(jobs, "monitor", lambda *a: None)
    monkeypatch.setattr(jobs, "reachable", lambda url: True)
    monkeypatch.setattr(jobs.kaggle, "configured", lambda: True)
    monkeypatch.setattr(jobs.kaggle, "owner", lambda: "test")
    options, rules = {}, []
    monkeypatch.setattr(jobs.kaggle, "submit", lambda *a, **kw: options.update(kw) or 9)
    monkeypatch.setattr(direct, "validate_target", lambda url: None)
    monkeypatch.setattr(direct, "ingress", lambda row, allow: rules.append((row["ip"], allow)))
    monkeypatch.setattr(runner, "install", lambda *a: None)
    monkeypatch.setattr(runner, "serve", lambda *a: None)
    app = FastAPI()
    app.include_router(gpu.router)
    api = TestClient(app)
    jobs.change_power(True)
    generation = jobs.status()["generation"]
    assert jobs.status()["v2c_direct"] and not jobs.status()["v2c_relay"]
    try:
        for mode in ("check", "publish", "off"):
            monkeypatch.setenv("NEWSREC_KAGGLE_V2C_CHECKPOINTS", "0" if mode == "off" else "1")
            csv = UploadFile(io.BytesIO(CSV.encode()), filename="demo.csv") if mode == "publish" else None
            dataset = "direct_test" if mode == "publish" else "v2c"
            run = jobs.submit("v2c", dataset, 1, 15, generation, csv)["id"]
            if mode == "publish":
                with cursor(engine) as cur:
                    cur.execute("UPDATE public.newsrec_runs SET created=created-interval '65 minutes'")
            url, token = options["relay"]
            headers = {"X-NewsRec-Run": run, "X-NewsRec-Key": token, "X-NewsRec-Address": "8.8.8.8"}
            assert url.endswith("v2c-direct")
            assert api.post(url, headers={**headers, "X-NewsRec-Key": "0"*64}).status_code == 403
            for ip in ("0.0.0.0/0", "127.0.0.1", "10.0.0.1", "224.0.0.1"):
                assert api.post(url, headers={**headers, "X-NewsRec-Address": ip}).status_code == 422
            result = api.post(url, headers=headers)
            assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
            assert result.json()["checkpoints"] is (mode != "off")
            with cursor(engine) as cur:
                cur.execute("SELECT deadline > now()+interval '9 minutes' FROM public.newsrec_v2c_access")
                assert cur.fetchone() == (True,)
            assert jobs.status()["v2c_checkpoints"] is (mode != "off")
            with cursor(engine) as cur:
                cur.execute("SELECT has_table_privilege(%s,'live_pipline_v2.build_checkpoints','INSERT')",
                            (name,))
                assert cur.fetchone() == (mode == "check",)
            assert api.post(url, headers=headers).status_code == 403
            other = create_engine(result.json()["url"])
            try:
                assert other.url.username == name and other.url.password not in str(jobs.status())
                with cursor(other) as cur:
                    cur.execute("""SELECT has_schema_privilege('live_pipline_v2', 'USAGE'),
                                    has_schema_privilege('live_pipline_v2_direct_test','USAGE')""")
                    assert cur.fetchone() == (dataset == "v2c", dataset == "direct_test")
                    cur.execute("SELECT has_table_privilege('public.newsrec_v2c_access','SELECT')")
                    assert cur.fetchone() == (False,)
                    cur.execute("SELECT has_schema_privilege('newsrec_v2c_admin','USAGE')")
                    assert cur.fetchone() == (False,)
                if mode == "off":
                    jobs.change_power(False)
                else:
                    with monkeypatch.context() as changes:
                        changes.setattr(connection, "engine", other)
                        code = runner.run("v2c", run, checkpoints=result.json()["checkpoints"])
                    assert code == 0, jobs.status()["job"]["metrics"]
                    assert jobs.status()["job"]["result"] == "completed"
                    if mode == "publish":
                        assert jobs.status()["job"]["metrics"]["checkpointed"] == 2
                    direct.cleanup(engine)
            finally:
                other.dispose()
            queue.finish(engine, run, "stopped", provider="COMPLETE")
            with cursor(engine) as cur:
                cur.execute("SELECT rolcanlogin FROM pg_roles WHERE rolname=%s", (name,))
                assert cur.fetchone() == (False,)
            assert rules[-2:] == [("8.8.8.8", True), ("8.8.8.8", False)]
        assert worker.calls == 2
    finally:
        if options:
            latest = jobs.status()["job"]
            if latest and not latest["confirmed"]:
                jobs.change_power(False)
                queue.finish(engine, latest["id"], "stopped", provider="COMPLETE")
        with cursor(engine) as cur:
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (name,))
            if cur.fetchone():
                cur.execute(f"DROP OWNED BY {name}")
                cur.execute(f"DROP ROLE {name}")


def setup_checkpoints(engine):
    from psycopg2 import sql
    from live_pipline_v2 import checkpoints, storage
    with cursor(engine) as cur:
        storage.init(cur, build.recipe())
        cur.execute(storage.INDEX)
        cur.execute("SELECT current_user")
        checkpoints.provision(cur, "live_pipline_v2", sql.Identifier(cur.fetchone()[0]))


def test_checkpoint_boundary_and_remainder(local, monkeypatch):
    """A real 10,000-row commit survives a failed second COPY, even with 128-row GPU batches."""
    from itertools import batched
    from live_pipline_v2 import checkpoints
    engine, _, worker = local
    setup_checkpoints(engine)
    monkeypatch.setattr(build.config, "KAGGLE_CHILD", True)

    def rows(path, batch_size):
        yield from batched((dict(id=str(i), title="Mumbai council meeting", text_embed="Council",
                                 date="2025-03-05T10:00:00Z") for i in range(10_003)), batch_size)

    monkeypatch.setattr(build, "read_csv", rows)
    metrics = {}
    original = checkpoints._save

    def fail_tail(engine, dataset, source, part, rows, count, progress):
        if part == 1:
            raise InterruptedError
        return original(engine, dataset, source, part, rows, count, progress)

    monkeypatch.setattr(checkpoints, "_save", fail_tail)
    with pytest.raises(InterruptedError):
        build.build_c(engine, "demo", 128, metrics.update, checkpoint_digest="a"*64)
    assert metrics["checkpointed"] == 10_000
    with cursor(engine) as cur:
        cur.execute("SELECT count(*) FROM live_pipline_v2.build_checkpoints")
        assert cur.fetchone() == (10_000,)
        cur.execute("SELECT count(*) FROM live_pipline_v2.articles")
        assert cur.fetchone() == (0,)

    monkeypatch.setattr(checkpoints, "_save", original)
    worker.calls = 0

    def stop_before_publish(**values):
        metrics.update(values)
        if values.get("phase") == "Publishing articles":
            raise InterruptedError

    with pytest.raises(InterruptedError):
        build.build_c(engine, "demo", 64, stop_before_publish, checkpoint_digest="a"*64)
    assert worker.calls == 1 and metrics["resumed"] == 10_000
    assert metrics["checkpointed"] == 10_003
    with cursor(engine) as cur:
        cur.execute("SELECT part,count(*) FROM live_pipline_v2.build_checkpoints GROUP BY part ORDER BY part")
        assert cur.fetchall() == [(0, 10_000), (1, 3)]


def test_checkpoint_recovery_after_failed_publication(local, monkeypatch, tmp_path):
    import hashlib
    engine, _, worker = local
    setup_checkpoints(engine)
    monkeypatch.setattr(build.config, "KAGGLE_CHILD", True)
    path = tmp_path / "input.csv"
    path.write_text(CSV, encoding="utf-8")
    build.build_c(engine, path)
    updated = CSV.replace("Chennai", "Mumbai")
    path.write_text(updated, encoding="utf-8")
    key = hashlib.sha256(path.read_bytes()).hexdigest()
    metrics = {}

    def interrupt(cur, mode):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(build, "rebuild", interrupt)
        with pytest.raises(InterruptedError):
            build.build_c(engine, path, 1, metrics.update, checkpoint_digest=key)
    assert metrics["checkpointed"] == 2 and metrics["resumed"] == 0
    with cursor(engine) as cur:
        cur.execute("SELECT count(*) FROM live_pipline_v2.articles WHERE title LIKE 'Chennai%'")
        assert cur.fetchone() == (2,)
        cur.execute("SELECT count(*) FROM live_pipline_v2.build_checkpoints")
        assert cur.fetchone() == (2,)
    worker.calls = 0
    result = build.build_c(engine, path, 2, metrics.update, checkpoint_digest=key)
    assert result["changed"] == metrics["resumed"] == 2 and worker.calls == 0
    with cursor(engine) as cur:
        cur.execute("SELECT count(*) FROM live_pipline_v2.articles WHERE title LIKE 'Mumbai%'")
        assert cur.fetchone() == (2,)
        cur.execute("SELECT count(*) FROM live_pipline_v2.build_checkpoints")
        assert cur.fetchone() == (0,)
    assert build.build_c(engine, path, 2, metrics.update, checkpoint_digest=key)["reused"] == 2
    assert metrics["checkpointed"] == metrics["resumed"] == worker.calls == 0


def test_checkpoint_rejects_changed_or_expired_blocks(local, monkeypatch, tmp_path):
    engine, _, worker = local
    setup_checkpoints(engine)
    monkeypatch.setattr(build.config, "KAGGLE_CHILD", True)
    path = tmp_path / "input.csv"
    path.write_text(CSV, encoding="utf-8")
    metrics = {}

    def interrupt(**values):
        metrics.update(values)
        if values.get("phase") == "Publishing articles":
            raise InterruptedError

    def save_then_interrupt(key):
        worker.calls = 0
        with pytest.raises(InterruptedError):
            build.build_c(engine, path, 2, interrupt, checkpoint_digest=key)
        assert metrics["resumed"] == 0 and worker.calls == 1

    save_then_interrupt("a" * 64)
    save_then_interrupt("b" * 64)
    with cursor(engine) as cur:
        cur.execute("UPDATE live_pipline_v2.build_checkpoints SET input_hash='stale' WHERE id='001'")
        assert cur.rowcount == 2
    save_then_interrupt("b" * 64)
    with cursor(engine) as cur:
        cur.execute("UPDATE live_pipline_v2.build_checkpoints SET saved_at=now()-interval '8 days'")
    save_then_interrupt("a" * 64)
    with cursor(engine) as cur:
        cur.execute("SELECT count(*) FROM live_pipline_v2.build_checkpoints")
        assert cur.fetchone() == (2,)


def test_corpus_setup_is_guarded_and_non_destructive(local, monkeypatch):
    engine, client, worker = local
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "test-admin")
    monkeypatch.setenv("NEWSREC_KAGGLE_JOBS", "0")
    url = "/api/v2c/initialize"
    headers = {"X-Admin-Token": "test-admin"}
    assert not client.get("/api/v2c/status").json()["initialized"]
    assert client.post(url).status_code == 401
    monkeypatch.setenv("NEWSREC_V2C_COMPUTE", "0")
    assert client.post(url, headers=headers).status_code == 403
    monkeypatch.setenv("NEWSREC_V2C_COMPUTE", "1")
    with studio.writer(engine):
        assert client.post(url, headers=headers).status_code == 409
    first = client.post(url, headers=headers).json()
    assert first["initialized"] and not first["ready"]
    with cursor(engine) as cur:
        cur.execute("DROP INDEX live_pipline_v2.v2_hnsw")
    assert client.get("/api/v2c/status").json()["needs_index"]
    assert client.post(url, headers=headers).json() == first
    assert worker.calls == 0
    with cursor(engine) as cur:
        cur.execute("UPDATE live_pipline_v2.state SET recipe='unrelated'")
    assert client.post(url, headers=headers).status_code == 409
    assert not client.get("/api/v2c/status").json()["compatible"]


def test_archive_search_depth_across_hash_partitions(local, tmp_path, monkeypatch):
    from live_pipline_v2 import retrieval, storage

    engine, client, _ = local
    # Exercise the same parent/child index layout as the hosted archive.
    with cursor(engine) as cur:
        ddl = storage.DDL.split("CREATE INDEX IF NOT EXISTS v2_recent", 1)[0]
        cur.execute(ddl.rstrip().removesuffix(";") + " PARTITION BY HASH (id)")
        for i in range(8):
            cur.execute(f"CREATE TABLE live_pipline_v2.part_{i} PARTITION OF "
                        f"live_pipline_v2.articles FOR VALUES WITH (MODULUS 8, REMAINDER {i})")
    path = tmp_path / "partitioned.csv"
    path.write_text(CSV)
    build.build_c(engine, path)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    try:
        params = dict(article_id="001", archive_wait=True, saved_neighbors=False)
        for override, expected in [(None, retrieval.HASH_ARCHIVE_EF_SEARCH), (64, 64), (96, 96),
                                   (None, retrieval.HASH_ARCHIVE_EF_SEARCH)]:
            query = params if override is None else {**params, "archive_ef": override}
            result = client.get("/api/v2c/recommend", params=query).json()
            assert result["vector_source"] == "hnsw"
            assert result["hnsw_ef"] == expected
            assert result["signals"]["retrieved"]["ann"] == 1
    finally:
        studio.read_engine().dispose()
        studio.hosted_reads.cache_clear()


def test_prepared_archive_checks_snapshot_and_keeps_live_ranking(local, tmp_path, monkeypatch):
    from live_pipline_v2 import archive_neighbors

    engine, client, worker = local
    path = tmp_path / "archive.csv"
    path.write_text(CSV)
    build.build_c(engine, path)
    params = dict(article_id="001", archive_wait=True, keywords=False, clusters=False,
                  entities=False, events=False, links=False)

    def run(**overrides):
        response = client.get("/api/v2c/recommend", params={**params, **overrides})
        assert response.status_code == 200
        return response.json()

    original = run()
    assert not original["archive_neighbors"]
    assert original["vector_source"] == "hnsw"
    assert original["hnsw_ef"] == 64
    assert run()["vector_source"] == "cache"
    assert not client.get("/api/v2c/status").json()["has_neighbor_table"]
    assert archive_neighbors.build(engine, "v2c") == 2
    with cursor(engine) as cur:
        cur.archive_neighbors = True
        cur.execute("SET LOCAL jit=on")
        result = studio.recommend(cur, "001", studio=True, archive_wait=True)
        assert result["vector_source"] == "saved"
        cur.execute("SHOW jit")
        assert cur.fetchone() == ("off",)
    # A replica can have the same timestamp and count but different content.
    with pytest.raises(ValueError, match="embeddings changed"), cursor(engine) as cur:
        generation, _ = archive_neighbors.generation(cur)
        ids, vectors = archive_neighbors.read_vectors(cur)
        vectors[0, 0] += 1
        archive_neighbors.install(cur, None, generation, ids, vectors)
    calls = worker.calls
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    try:
        with cursor(studio.read_engine()) as cur:
            cur.execute("SHOW transaction_read_only")
            assert cur.fetchone() == ("on",)
        assert client.get("/api/v2c/status").json()["has_neighbor_table"]
        fast = run()
        assert fast["archive_neighbors"]
        assert fast["saved_neighbors"] and fast["vector_source"] == "saved"
        assert fast["hnsw_ef"] is None
        for depth in (64, 96, 64):
            live = run(saved_neighbors=False, archive_ef=depth)
            assert not live["saved_neighbors"] and not live["archive_neighbors"]
            assert live["vector_source"] == "hnsw" and live["hnsw_ef"] == depth
            assert live["results"] == original["results"]
        assert run(ann=False, saved_neighbors=False)["vector_source"] == "off"
        assert run(saved_neighbors=False, archive_wait=False)["hnsw_ef"] == 128
        for depth in (40, 129):
            assert client.get("/api/v2c/recommend", params={**params, "archive_ef": depth}).status_code == 422
        assert fast["signals"] == original["signals"]
        assert fast["results"] == original["results"]
        assert not run(archive_wait=False)["archive_neighbors"]
        assert run(ann=False)["results"] == []
        assert run(freshness=False)["results"][0]["score"] < fast["results"][0]["score"]
        assert client.get("/api/v2c/preview", params=params).json()["results"] == []
        assert client.get("/api/v2c/recommend", params={**params, "dataset": "unknown"}).status_code == 404
        assert worker.calls == calls
        with cursor(engine) as cur:
            cur.execute("DELETE FROM live_pipline_v2.archive_neighbors WHERE id='001'")
        assert not run()["archive_neighbors"]
        assert archive_neighbors.build(engine, "v2c") == 2
        path.write_text(CSV + "003,Chennai council funds repairs to road network,City,2025-03-06T10:00:00Z,,City\n")
        build.build_c(engine, path)
        updated = run()
        assert not updated["archive_neighbors"]
        assert "003" in {row["id"] for row in updated["results"]}
    finally:
        studio.read_engine().dispose()
        studio.hosted_reads.cache_clear()


def test_hosted_archive_revalidates_registration_and_recovers(local, tmp_path, monkeypatch):
    from live_pipline_v2 import archive_neighbors

    engine, client, _ = local
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "test-admin")
    name = "archive_test"
    params = dict(dataset=name, article_id="001", archive_wait=True)
    response = client.post("/api/v2c/datasets", json=dict(id=name, name="Test archive"),
                           headers={"X-Admin-Token": "test-admin"})
    assert response.status_code == 201
    path = tmp_path / "archive.csv"
    path.write_text(CSV)
    build.build_c(engine, path, dataset_id=name)
    archive_neighbors.build(engine, name)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("NEWSREC_V2C_ENABLED", "1")
    monkeypatch.setattr(studio, "_archive_schemas", set())
    url = "/api/v2c/recommend"
    try:
        assert client.get("/api/v2c/status", params={"dataset": name}).json()["has_neighbor_table"]
        with monkeypatch.context() as m:
            def unexpected(*args, **kwargs):
                pytest.fail("registration should be checked inside retrieval SQL")
            m.setattr(studio, "registered", unexpected)
            saved = client.get(url, params=params).json()
            assert saved["archive_neighbors"]
            assert saved["results"]
            assert client.get(url, params=params).json()["results"] == saved["results"]
            direct = dict(params, saved_neighbors=False)
            assert client.get(url, params=direct).json()["vector_source"] == "hnsw"
            assert client.get(url, params=direct).json()["vector_source"] == "hnsw"
            assert client.get("/api/v2c/preview", params=params).status_code == 200
            connection = studio.read_engine().raw_connection()
            stale = connection.driver_connection
            connection.close()
            stale.close()
            assert client.get(url, params=params).json()["archive_neighbors"]
        with cursor(engine, name) as cur:
            cur.execute("DROP TABLE live_pipline_v2.archive_neighbors")
        assert client.get(url, params=params).json()["vector_source"] == "hnsw"
        assert client.get(url, params=params).json()["vector_source"] == "cache"
        archive_neighbors.build(engine, name)
        assert client.get(url, params=params).json()["archive_neighbors"]
        with cursor(engine) as cur:
            cur.execute("DELETE FROM public.newsrec_v2c_datasets WHERE id=%s", (name,))
        assert client.get(url, params=params).status_code == 404
        assert client.get(url, params=direct).status_code == 404
        assert client.get(url, params=dict(direct, dataset="unknown")).status_code == 404
    finally:
        studio.read_engine().dispose()
        studio.hosted_reads.cache_clear()


def test_archive_cosine_search_across_blocks():
    from live_pipline_v2.archive_neighbors import nearest

    vectors = np.array([[2., 0.], [-1., 0.], [1., 1.], [0., 3.], [0., -1.]])
    rows = np.vstack(list(nearest(vectors, width=2, batch=2)))
    assert rows[[0, 3]].tolist() == [[0, 2], [3, 2]]
    with pytest.raises(ValueError):
        list(nearest(np.zeros((2, 3))))


def test_filter_counts_follow_publication_and_skip_scheduled_articles(local, tmp_path, monkeypatch):
    engine, client, _ = local
    path = tmp_path / "stories.csv"
    path.write_text(CSV)
    build.build_c(engine, path)
    scans = []
    execute = studio.DatasetCursor.execute

    def count_scans(cur, statement, *args, **kwargs):
        if "GROUP BY GROUPING SETS" in str(statement):
            scans.append(cur.dataset_schema)
        return execute(cur, statement, *args, **kwargs)

    monkeypatch.setattr(studio.DatasetCursor, "execute", count_scans)

    def years():
        return [row["year"] for row in client.get("/api/v2c/filters").json()["years"]]

    assert years() == years() == [2025]
    assert len(scans) == 1
    path.write_text(CSV + "003,Chennai council funds repairs to road network,City work,2024-03-06T10:00:00Z,,City\n")
    build.build_c(engine, path)
    assert years() == years() == [2025, 2024]
    assert len(scans) == 2
    # CSV builds reject scheduled articles. Simulate a legacy publication.
    with cursor(engine) as cur:
        cur.execute("""UPDATE live_pipline_v2.articles SET published='2099-03-06' WHERE id='003';
                       UPDATE live_pipline_v2.state
                       SET snapshot=jsonb_set(snapshot,'{built_at}',to_jsonb(clock_timestamp()))""")
    assert years() == years() == [2025]
    assert len(scans) == 4


def test_neighbor_reuse_expires_when_a_new_snapshot_is_published(local, tmp_path):
    engine, client, _ = local
    path = tmp_path / "stories.csv"
    path.write_text(CSV)
    build.build_c(engine, path)
    # Disable the other retrieval branches so a stale ANN pool cannot be masked.
    query = dict(article_id="001", keywords=False, clusters=False, entities=False,
                 events=False, links=False, ann=True)

    def matches():
        result = client.get("/api/v2c/recommend", params=query)
        assert result.status_code == 200
        return {row["id"] for row in result.json()["results"]}

    assert matches() == matches() == {"002"}
    path.write_text(CSV + "003,Chennai council funds repairs to road network,City work,2025-03-06T10:00:00Z,,City\n")
    build.build_c(engine, path)
    assert "003" in matches()


def test_studio_signals_and_preview_follow_actual_retrieval(local, tmp_path):
    engine, client, worker = local
    path = tmp_path / "linked.csv"
    path.write_text('''articleId,title,description,postPublishDate,section,linked_ids
001,Chennai court hears petition 123/2025 on road repair,District roads,2025-03-05T10:00:00Z,City,"[""002""]"
002,Chennai court delays petition 123/2025 on road repair,District roads,2025-03-06T10:00:00Z,City,[]
003,Monsoon outlook for coastal towns,Climate,2025-03-07T10:00:00Z,Weather,[]
''')
    build.build_c(engine, path)
    calls = worker.calls
    articles = client.get("/api/v2c/articles?has_event_key=true").json()["articles"]
    assert [a["id"] for a in articles] == ["002", "001"]
    assert all(a["event_keys"] == ["case:123/2025"] for a in articles)

    def run(endpoint="recommend", **params):
        response = client.get("/api/v2c/" + endpoint, params={"article_id": "001", **params})
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        return response.json()

    data = run(archive_wait=True)
    best = data["results"][0]
    assert best["id"] == "002"
    assert best["event_keys"] == best["reasons"]["event_keys"] == ["case:123/2025"]
    assert best["reasons"]["weights"]["event"] == .06
    assert best["reasons"]["weights"]["link"] == .14
    signals = data["signals"]
    assert signals["outgoing_links"] == 1
    assert set(best["retrieved_by"]) == set(signals["retrieved"])
    assert all(value == 1 for value in signals["scored"].values())
    assert signals["retrieved"]["ann"] == data["considered"] == 2
    for key in data["controls"]:
        other = run(**{key: False})
        assert other["signals"]["retrieved"].get(key, 0) == 0
        assert other["signals"]["scored"].get(key, 0) == 0
        assert key not in other["results"][0]["retrieved_by"]
    disabled = dict.fromkeys(signals["retrieved"], False)
    preview = run("preview")
    assert preview["index_built_at"] == data["index_built_at"]
    assert [row["id"] for row in preview["results"]] == ["002"]
    assert "score" not in preview["results"][0]
    assert not run("preview", **dict(disabled, ann=True))["results"]
    assert run("preview", **dict(disabled, links=True))["results"] == preview["results"]
    assert client.get("/api/v2c/preview?article_id=001&dataset=unknown").status_code == 404
    assert worker.calls == calls


def test_studio_archive_dates_allow_later_coverage_and_respect_as_of(local, tmp_path):
    from datetime import datetime, timezone
    from live_pipline_v2.retrieval import recommend

    engine, client, _ = local
    path = tmp_path / "archive.csv"
    path.write_text("""articleId,title,description,postPublishDate,section
001,Chennai court hears petition 123/2014 on road repair,District roads,2015-03-05T10:00:00Z,City
002,Chennai court records petition 123/2014 on road repair,District roads,2014-03-05T10:00:00Z,City
011,Chennai court hears petition 111/2014 on road repair,District roads,2016-03-05T10:00:00Z,City
012,Chennai court hears petition 112/2014 on road repair,District roads,2017-03-05T10:00:00Z,City
013,Chennai court hears petition 113/2014 on road repair,District roads,2018-03-05T10:00:00Z,City
014,Chennai court hears petition 114/2014 on road repair,District roads,2019-03-05T10:00:00Z,City
003,Chennai court resolves petition 123/2014 on road repair,District roads,2025-03-05T10:00:00Z,City
004,Chennai court rejects petition 789/2014 on road repair,District roads,2025-03-06T10:00:00Z,City
""")
    build.build_c(engine, path)
    page = client.get("/api/v2c/articles", params={"from_day": "2015-01-01", "to_day": "2015-12-31"})
    assert [a["id"] for a in page.json()["articles"]] == ["001"]

    # Headline retrieval must reach past the first four follow-ups without
    # help from the vector index, entity names or the exact case key.
    params = dict(article_id="001", archive_wait=True, ann=False, events=False,
                  clusters=False, entities=False, links=False)
    for endpoint in ("preview", "recommend"):
        response = client.get(f"/api/v2c/{endpoint}", params=params)
        assert response.status_code == 200
        assert [r["id"] for r in response.json()["results"]] == ["003", "002"]

    best = response.json()["results"][0]
    assert best["reasons"]["freshness_age_days"] == 0
    assert best["reasons"]["weights"]["freshness"] == .01
    assert best["retrieved_by"] == ["keywords"]

    with cursor(engine) as cur:
        past = recommend(cur, "001", as_of=datetime(2016, 1, 1, tzinfo=timezone.utc),
                         studio=True, archive_wait=True)
    assert [r["id"] for r in past["results"]] == ["002"]
    assert past["results"][0]["reasons"]["freshness_age_days"] == 0


def test_event_evidence_uses_published_root_and_rejects_stale_runs(local, tmp_path):
    engine, client, worker = local
    path = tmp_path / "events.csv"
    path.write_text(CSV + "003,Chennai council votes on road repair funding,District work,2025-03-06T10:00:00Z,,City\n"
                    "004,Monsoon outlook for coastal towns,Climate,2025-03-07T10:00:00Z,,Weather\n")
    build.build_c(engine, path)
    data = client.get("/api/v2c/recommend?article_id=002").json()
    match = next(r for r in data["results"] if r["id"] == "003")
    assert match["entities"] == match["reasons"]["entities"] == ["district:chennai"]
    assert match["reasons"]["weights"]["entities"] == .02
    assert match["reasons"]["weights"]["cluster"] == .055
    assert "event" not in match["reasons"]["weights"]
    calls = worker.calls
    params = dict(article_id="002", match_id="003", generation=data["index_built_at"])

    def evidence(**changes):
        return client.get("/api/v2c/event-evidence", params={**params, **changes})

    reply = evidence()
    assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
    proof = reply.json()
    assert proof["root"]["id"] == "001"
    assert [row["id"] for row in proof["comparisons"]] == ["002", "003"]
    for row in proof["comparisons"]:
        assert row["entities"] == ["district:chennai"] and "repair" in row["terms"]
        assert row["affinity"] >= row["threshold"] == .91
        assert sum(row["weights"].values()) == pytest.approx(row["affinity"], abs=2e-6)
    assert len(evidence(match_id="001").json()["comparisons"]) == 1
    assert evidence(match_id="002").status_code == 422
    assert evidence(match_id="004").status_code == 409
    assert evidence(generation="old").status_code == 409
    assert evidence(dataset="missing").status_code == 404
    assert worker.calls == calls
    with cursor(engine) as cur:
        cur.execute("DELETE FROM live_pipline_v2.articles WHERE id='001'")
    assert evidence().status_code == 409


def test_atomic_build_and_studio(local, tmp_path, monkeypatch):
    engine, client, worker = local
    path = tmp_path / "stories.csv"
    path.write_text(CSV)
    assert not client.get("/api/v2c/status").json()["ready"]
    first = build.build_c(engine, path, 1)
    assert first["changed"] == 2 and first["clusters"]["events"] == 1
    assert build.build_c(engine, path, 1)["reused"] == 2 and worker.calls == 2
    assert client.get("/api/v2c/status").json()["ready"]
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "test-admin")
    existing = client.post("/api/v2c/initialize", headers={"X-Admin-Token": "test-admin"}).json()
    assert existing["ready"] and existing["articles"] == 2
    page = client.get("/api/v2c/articles?q=chennai&size=1").json()
    article = page["articles"][0]
    assert page["more"] and article["id"] == "002" and article["image"].endswith("b.jpg")
    next_page = client.get("/api/v2c/articles", params=dict(
        before=article["published"], last_id="002", q="chennai")).json()
    assert not next_page["more"] and next_page["articles"][0]["id"] == "001"
    assert client.get("/api/v2c/articles?q=001").json()["articles"][0]["id"] == "001"
    filters = client.get("/api/v2c/filters").json()
    assert filters["sections"] == [{"name": "City", "count": 2}]
    assert filters["years"] == [dict(year=2025, count=2, first_day="2025-03-05", last_day="2025-03-05")]
    def ids(**params):
        resp = client.get("/api/v2c/articles", params=params)
        assert resp.status_code == 200
        return [item["id"] for item in resp.json()["articles"]]
    assert ids(q="Chennai road", match="headline") == ["002", "001"]
    assert ids(q="Chennai road", match="phrase") == []
    assert ids(q="council approves", match="phrase") == ["001"]
    assert ids(q="001", match="id", from_day="2025-03-05", to_day="2025-03-05") == ["001"]
    assert ids(q="Chennai", match="id") == []
    assert ids(q="001", match="headline") == []
    assert ids(oldest=True, size=1) == ["001"]
    assert ids(oldest=True, before=page["articles"][0]["published"], last_id="001") == ["002"]
    assert client.get("/api/v2c/articles?match=unknown").status_code == 422
    pick = dict(shuffle=True, section="City", grouped=True, avoid="002",
                from_day="2025-03-05", to_day="2025-03-05")

    def sample(**options):
        return client.get("/api/v2c/articles", params={**pick, **options})

    assert sample().json() == {"articles": next_page["articles"], "more": False}
    assert ids(pool=True, size=40, section="City", grouped=True, from_day="2025-03-05",
               to_day="2025-03-05") == ["002", "001"]
    assert sample(pool=True).status_code == 422
    assert sample(q="002").json()["articles"] == [article]
    assert sample(grouped=False).json()["articles"] == []
    assert sample(section="Other").json()["articles"] == []
    assert sample(from_day="2025-03-06", to_day="2025-03-07").json()["articles"] == []
    assert sample(to_day="2025-03-04").status_code == 422
    assert sample(before=article["published"], last_id="002").status_code == 422
    route = "/api/v2c/recommend?article_id=001"
    result = client.get(route)
    assert "retrieve;dur=" in result.headers["server-timing"]
    data = result.json()
    assert data["timing_ms"]["server"] >= data["timing_ms"]["total"]
    best = data["results"][0]
    assert best["reasons"]["cluster"] == "event" and best["image"].endswith("b.jpg")
    assert sum(best["reasons"]["weights"].values()) == pytest.approx(best["score"], abs=1e-6)
    options = dict.fromkeys(data["controls"], False)
    assert client.get("/api/v2c/recommend", params={"article_id": "001", **options}).json()["considered"] == 0
    options["ann"] = True
    alt = client.get("/api/v2c/recommend", params={"article_id": "001", **options}).json()["results"][0]["reasons"]
    assert not alt["entities"] and set(alt["weights"]) == {"similarity", "headline"}
    assert client.get(route + "&top_k=21").status_code == 422

    path.write_text(CSV.replace("approves", "rejects"))
    worker.bad = True
    with pytest.raises(ValueError, match="order"):
        build.build_c(engine, path)
    worker.bad = False
    monkeypatch.setattr(build, "activate", lambda cur, **kwargs: pytest.fail("index failed"))
    with pytest.raises(pytest.fail.Exception, match="index failed"):
        build.build_c(engine, path)
    assert "approves" in client.get(route).json()["source"]["title"]
    path.write_text(CSV.replace("002,", "001,"))
    with pytest.raises(ValueError, match="repeated"):
        build.build_c(engine, path, 1)


def test_v2c_kaggle_writer_without_ddl(local, monkeypatch, tmp_path):
    """Run a real queue check and publication with a restricted login and stand-in inference."""
    import hashlib
    import io
    import uuid
    from sqlalchemy import create_engine
    from db import kaggle_queue as queue, connection
    from deploy import kaggle_job as runner

    engine, client, worker = local
    with cursor(engine) as cur:
        cur.execute("SELECT rolsuper FROM pg_roles WHERE rolname=current_user")
        if not cur.fetchone()[0]:
            pytest.skip("Disposable database needs SET ROLE for the restricted writer test")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "test-admin")
    monkeypatch.setattr(build.config, "KAGGLE_CHILD", True)
    monkeypatch.setattr(runner, "install", lambda *a: None)
    monkeypatch.setattr(runner, "serve", lambda role: None)
    assert client.post("/api/v2c/initialize", headers={"X-Admin-Token":"test-admin"}).is_success
    queue.bootstrap(engine)
    queue.switch(engine, True)
    role = "writer_" + uuid.uuid4().hex
    restricted = create_engine(engine.url, connect_args={"options": "-c role=" + role})
    with cursor(engine) as cur:
        cur.execute(f"""CREATE ROLE {role} NOLOGIN;
            GRANT USAGE ON SCHEMA live_pipline_v2 TO {role};
            GRANT SELECT, UPDATE (changed) ON public.newsrec_power TO {role};
            GRANT SELECT, UPDATE ON public.newsrec_runs, live_pipline_v2.state TO {role};
            GRANT SELECT, DELETE ON public.newsrec_payload TO {role};
            GRANT SELECT, INSERT, UPDATE ON live_pipline_v2.articles TO {role};
            GRANT SELECT, INSERT, DELETE ON live_pipline_v2.postings TO {role}""")
    try:
        monkeypatch.setattr(connection, "engine", restricted)
        for raw in (b"", CSV.encode()):
            key = uuid.uuid4().hex
            with queue.tx(engine) as db:
                generation = queue.power(db)["generation"]
            queue.stage(engine, dict(id=key, role="v2c", dataset="v2c", target=queue.fingerprint(engine.url),
                split=False, batch=2, minutes=10, bytes=len(raw), digest=hashlib.sha256(raw).hexdigest()),
                io.BytesIO(raw), generation)
            result = runner.run("v2c", key)
            with queue.tx(engine) as db:
                job = queue.latest(db)
            assert result == 0 and job["result"] == "completed", job["metrics"]
            assert worker.calls == int(bool(raw))
            queue.finish(engine, key, "completed", provider="COMPLETE")
        assert client.get("/api/v2c/status").json()["articles"] == 2
    finally:
        restricted.dispose()
        with cursor(engine) as cur:
            cur.execute(f"DROP OWNED BY {role}; DROP ROLE {role}")
        queue.switch(engine, False)


def test_local_compute(local, monkeypatch):
    _, client, _ = local
    path = "/api/v2c/compute"
    assert client.post(path).status_code == 403
    headers = {"X-NewsRec-Compute": "v2c", "Content-Type": "text/csv"}
    assert client.post(path, headers={**headers, "Origin": "https://remote.invalid"}).status_code == 403
    assert client.post(path, headers=headers, content=b"").status_code == 422
    for url in (path, path + "?refresh_only=true"):
        assert client.post(url, headers=headers, content=CSV).status_code == 202
        for i in range(200):
            status = client.get("/api/v2c/status").json()
            if not status["job"]["running"]:
                break
            time.sleep(.05)
        assert status["ready"] and status["job"]["phase"] == "Complete", status
    monkeypatch.setenv("RENDER", "true")
    assert client.post(path, headers=headers, content=CSV).status_code == 403


def test_invalid_input_and_legacy_read(local, tmp_path, monkeypatch):
    from src import data_loader
    from live_pipline_v2.retrieval import recommend
    engine, client, _ = local
    path = tmp_path / "articles.csv"
    path.write_text(CSV)
    build.build_c(engine, path)
    with cursor(engine) as cur:
        cur.execute("ALTER TABLE live_pipline_v2.state DROP COLUMN snapshot")
        assert recommend(cur, "001")["article_id"] == "001"
    assert not client.get("/api/v2c/status").json()["ready"]
    # A missing publication snapshot does not mean an empty article table.
    counts = client.get("/api/v2c/datasets?counts=true").json()["datasets"]
    assert next(d["article_count"] for d in counts if d["id"] == "v2c") == 2
    assert client.get("/api/v2c/articles").status_code == 503
    assert client.get("/api/v2c/recommend?article_id=001").status_code == 503
    for invalid in (CSV.replace(",City", ",City,extra"), CSV.replace("2025-", "2099-"),
                    CSV.replace("title,", "articleId,"), CSV.replace("2025-", "wrong-")):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            list(build.read_csv(path, 128))
    monkeypatch.setattr(data_loader, "get_embedder_tokenizer", lambda: None)
    with pytest.raises(ValueError, match="tokenizer"):
        list(build.read_csv(path, 128))


def test_named_destinations_are_isolated(local, tmp_path, monkeypatch):
    engine, client, worker = local
    monkeypatch.setenv("NEWSREC_ADMIN_TOKEN", "test-admin")
    headers = {"X-Admin-Token": "test-admin"}
    url = "/api/v2c/datasets"
    body = dict(id="city_1", name="City Desk")
    assert client.post(url, json=body).status_code == 401
    assert client.post(url, json=body, headers=headers).status_code == 201
    assert client.post(url, json=body, headers=headers).status_code == 409
    assert client.post(url, json=dict(body, id="v2c"), headers=headers).status_code == 409
    assert client.post(url, json=dict(body, id="x;DROP"), headers=headers).status_code == 422
    assert client.get("/api/v2c/status?dataset=missing").status_code == 404
    assert client.get("/api/v2c/status?dataset=../test").status_code == 422
    assert client.post("/api/v2c/initialize", headers=headers).status_code == 200
    assert {"v2c", "city_1"} <= {item["id"] for item in client.get(url).json()["datasets"]}
    empty = client.get(url, params={"counts": True}).json()["datasets"]
    assert {d["id"]: d["article_count"] for d in empty if d["id"] in {"v2c", "city_1"}} == {"v2c": 0, "city_1": 0}
    assert all("article_count" not in d for d in client.get(url).json()["datasets"])
    path = tmp_path / "city.csv"
    path.write_text(CSV.replace("Chennai", "Mumbai").replace("District work", "live_pipline_v2.state"))
    assert build.build_c(engine, path, 1, dataset_id="city_1")["changed"] == 2
    assert build.build_c(engine, path, 1, dataset_id="city_1")["reused"] == 2
    assert not client.get("/api/v2c/status").json()["ready"]
    path.write_text(CSV)
    assert build.build_c(engine, path, 1)["changed"] == 2
    counts = client.get(url, params={"counts": True}).json()["datasets"]
    assert {d["id"]: d["article_count"] for d in counts}["city_1"] == 2
    assert client.post("/api/v2c/compute?dataset=city_1",
                       headers={"X-NewsRec-Compute": "v2c", "Content-Type": "text/csv"},
                       content=CSV.replace("Chennai", "Pune")).status_code == 202
    for _ in range(200):
        job = client.get("/api/v2c/status?dataset=city_1").json()["job"]
        if not job["running"]:
            break
        time.sleep(.05)
    assert job["phase"] == "Complete" and job["dataset"] == "city_1"
    assert client.get("/api/v2c/status").json()["job"] is None
    for key, city in [("city_1", "Pune"), ("v2c", "Chennai")]:
        params = {"dataset": key}
        status = client.get("/api/v2c/status", params=params).json()
        assert status["ready"] and status["articles"] == 2
        assert client.get("/api/v2c/filters", params=params).json()["sections"][0]["count"] == 2
        articles = client.get("/api/v2c/articles", params=params).json()["articles"]
        assert all(city in a["title"] for a in articles)
        recs = client.get("/api/v2c/recommend", params=dict(params, article_id="001")).json()
        assert city in recs["results"][0]["title"]
