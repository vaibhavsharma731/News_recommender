"""Opt-in synthetic load check. Use a fresh loopback newsrec_probe_<12 hex> DB."""
import os
import socket
import threading
import time

import pytest


@pytest.mark.skipif(os.environ.get("NEWSREC_TEST_V2C_SCALE") != "1", reason="100k capacity trial")
def test_v2c_scale(monkeypatch):
    import uvicorn
    from fastapi import FastAPI
    from db.connection import engine
    from live_pipline_v2 import benchmark, ingestion, studio
    from live_pipline_v2.clustering import rebuild
    from live_pipline_v2.scale_fixture import build_fixture

    assert engine.url.database == os.environ.get("DB_TEST_NAME")
    start = time.perf_counter()
    build_fixture(engine)  # Also checks database name, address and schema absence.
    grouped = time.perf_counter()
    with ingestion.cursor(engine) as cur:
        counts = rebuild(cur, "c")
        assert not studio.snapshot(cur)["ready"]  # Real worker contract rejects synthetic vectors.
    print("Build and C refresh seconds", round(grouped - start, 2),
          round(time.perf_counter() - grouped, 2), counts)
    # Scope the synthetic recipe to the test process. The DB remains marked synthetic.
    monkeypatch.setattr(ingestion, "recipe", lambda: "synthetic")
    monkeypatch.setattr(studio, "recipe", lambda: "synthetic")
    monkeypatch.delenv("RENDER", raising=False)
    app = FastAPI()
    app.include_router(studio.router)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            assert server.started
            for clients in (1, 4):
                report = benchmark.measure(engine, 500, clients, 25, port, studio=True)
                print(report, flush=True)
                assert report["hnsw_used"] and report["posting_index_used"]
                assert not report["errors"] and not report["empty"]
                assert report["p50_p95_p99_ms"][2] <= 500
        finally:
            server.should_exit = True
            thread.join(10)
