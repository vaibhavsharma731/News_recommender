"""One-shot compute process launched by a private notebook, never by the web server."""
import itertools
import os
from pathlib import Path
import re
import runpy
import secrets
import socket
import subprocess
import sys
import threading
from time import monotonic, sleep


def direct_database(run):
    import ipaddress
    import requests
    from sqlalchemy.engine import make_url

    origin = os.environ.pop("NEWSREC_RELAY_URL")
    token = os.environ.pop("NEWSREC_RELAY_KEY")
    if not origin.startswith("https://"):
        raise ValueError("HTTPS required")
    response = requests.get("https://checkip.amazonaws.com/", timeout=8, allow_redirects=False)
    response.raise_for_status()
    ip = str(ipaddress.IPv4Address(response.text.strip()))
    response = requests.post(origin, headers={"X-NewsRec-Run": run, "X-NewsRec-Key": token,
                                              "X-NewsRec-Address": ip}, timeout=35, allow_redirects=False)
    if response.status_code != 200:
        raise RuntimeError("Direct access unavailable")
    access = response.json()
    url = make_url(access["url"])
    if not url.host.endswith(".rds.amazonaws.com") or not url.username.startswith("newsrec_v2c_writer_"):
        raise ValueError("Expected a dedicated RDS writer")
    os.environ["DATABASE_URL"] = url.render_as_string(hide_password=False)
    secure_database("DATABASE_URL")
    # New AWS ingress can take a few seconds to propagate. Verify TLS and
    # login before the worker makes its single, non-repeatable queue claim.
    import psycopg2
    for attempt in range(5):
        try:
            dsn = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql")
            psycopg2.connect(dsn.render_as_string(hide_password=False), connect_timeout=4).close()
            return access.get("checkpoints") is True
        except psycopg2.OperationalError:
            if attempt == 4:
                raise
            sleep(2)


def secure_database(key):
    import certifi
    import requests
    from sqlalchemy.engine import make_url

    url = make_url(os.environ[key])
    if url.drivername not in {"postgresql", "postgresql+psycopg2"} or not url.host or not url.database:
        raise ValueError("Expected a PostgreSQL host and database")
    ca = certifi.where()
    if url.host.endswith(".rds.amazonaws.com"):
        ca = str(Path("rds.pem").absolute())
        if not Path(ca).exists():
            response = requests.get("https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem",
                                    timeout=10)
            response.raise_for_status()
            Path(ca).write_bytes(response.content)
    url = url.update_query_dict(dict(sslmode="verify-full", sslrootcert=ca))
    os.environ[key] = url.render_as_string(hide_password=False)


def install(role, stop):
    # A withdrawn job never installs model packages. Keep credentials out of pip.
    packages = ["python-multipart", "fastapi>=0.115", "uvicorn", "boto3",
                "sentence-transformers>=3.0.0"]
    if role != "precompute":
        packages += ["gliner==0.2.30", "sentencepiece", "protobuf"]
    env = {key: value for key, value in os.environ.items()
           if key in {"HOME", "PATH", "LANG", "LD_LIBRARY_PATH", "TMPDIR", "VIRTUAL_ENV"}}
    deadline = monotonic() + 240
    with subprocess.Popen([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *packages], env=env) as proc:
        while proc.poll() is None:
            if stop.wait(.25) or monotonic() >= deadline:
                proc.kill()
                if stop.is_set():
                    raise InterruptedError("Installation cancelled")
                raise TimeoutError("Package installation timed out")
        if proc.returncode:
            raise RuntimeError("Package installation failed")


def serve(role):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU assigned")
    model = runpy.run_path("model.py")
    import uvicorn
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    endpoint = "http://127.0.0.1:" + str(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(model["app"], log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = monotonic() + 60
    while not server.started:
        if monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("Model server failed")
        sleep(.1)
    from src.model_registry import server_models
    server_models.configure_remote(endpoint, role="precompute" if role == "precompute" else "live")
    os.environ["NEWSREC_V2C_WORKER_URL"] = endpoint
    return model["worker_metrics"]


def record(job, create=False):
    from db.connection import SessionLocal, resolve_schema, set_search_path, use_store
    from db.repository import ArticleRepository
    from sqlalchemy import text
    from api.editor_routes import _require_idle, _require_live_dataset, _precompute_strategy

    key = "kg-" + job["id"]
    cached = job["role"] == "precompute"
    with use_store("cached" if cached else "live"), SessionLocal() as db:
        schema = resolve_schema(db, job["dataset"])
        set_search_path(db, schema)
        if create:
            db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:schema))"), dict(schema=schema))
            (_precompute_strategy if cached else _require_live_dataset)(db, job["dataset"])
            _require_idle(db, job["dataset"])
            ArticleRepository.create_job(db, key, "kaggle.csv", pipeline_type="cached" if cached else "live",
                                         reverse_strategy="cached" if cached else None)
        row = ArticleRepository.get_job(db, key)
        if not row:
            raise RuntimeError("Missing ingestion record")
        stage = re.match(r"STAGE:([A-Z_0-9]+)", row.message or "")
        return dict(processed=row.processed_articles, total=row.total_articles, status=row.status,
                    phase=stage.group(1).replace("_", " ").title() if stage else "Processing")


def execute(job, path, metrics, *, checkpoints=False):
    from db.connection import engine, use_store
    with use_store("cached" if job["split"] else "live"):
        role = job["role"]
        if role == "v2c":
            from live_pipline_v2.build import build_c
            metrics.update(build_c(engine, path, job["batch"], progress=metrics.update,
                                   dataset_id=job["dataset"],
                                   checkpoint_digest=job["digest"] if checkpoints else None))
        else:
            key = "kg-" + job["id"]
            if role == "live":
                from api.editor_routes import _run_live_csv_worker
                _run_live_csv_worker(job["dataset"], key, path, job["batch"])
            else:
                from db.pipeline import run_ingestion_pipeline
                run_ingestion_pipeline(path, key, dataset_id=job["dataset"], embedding_batch_size=job["batch"])
            metrics.update(record(job))
            if metrics["status"] != "completed":
                return "stopped" if metrics["status"] == "cancelled" else "failed"
    return "completed"


def check_v2c(engine, dataset="v2c", *, checkpoints=False, worker="a"):
    from db.kaggle_queue import scoped
    from live_pipline_v2.ingestion import cursor, recipe
    from live_pipline_v2.storage import check_writer

    with cursor(engine, dataset) as cur:
        cur.execute("SET LOCAL statement_timeout='10s'")
        cur.execute(scoped("""SELECT has_table_privilege('public.newsrec_payload', 'SELECT')
                       AND has_table_privilege('public.newsrec_payload', 'DELETE')""", worker))
        if not cur.fetchone()[0]:
            raise PermissionError("Missing CSV queue privileges")
        check_writer(cur, recipe())
        if checkpoints:
            from live_pipline_v2.checkpoints import check_access
            check_access(cur)


def run(role, key, *, checkpoints=False, worker="a"):
    from functools import partial
    from types import SimpleNamespace
    import psutil
    from db import kaggle_queue as queue
    from db.connection import engine, cached_engine
    from src import compute_control as control

    relay = None
    if role == "v2c" and os.environ.get("NEWSREC_RELAY_URL"):
        from kaggle_relay import Relay
        relay = Relay(os.environ.pop("NEWSREC_RELAY_URL"), os.environ.pop("NEWSREC_RELAY_KEY"), key)
    transport = relay or SimpleNamespace(**{
        name: partial(getattr(queue, name), worker=worker)
        for name in ("claim", "download", "tick", "finish")
    })
    try:
        job = transport.claim(engine, key, role)
    except Exception:
        return 22 if relay else 21
    if not job:
        return 22 if os.getenv("NEWSREC_COLAB_IMPORT") else 0
    started = monotonic()
    stop = threading.Event()
    done = threading.Event()
    metrics = {"phase": "Fetching CSV"}
    path = Path("input.csv")
    result = "failed"
    running = False
    devices = None

    def work():
        nonlocal running, devices, result
        try:
            target = cached_engine if job["split"] else engine
            if not relay and queue.fingerprint(target.url) != job["target"]:
                metrics["hint"] = "Use the same PostgreSQL host, port and database as the selected destination."
                raise RuntimeError("Wrong target database")
            if role == "v2c":
                metrics["phase"] = "Checking V2-C access"
                try:
                    if not relay:
                        check_v2c(engine, job["dataset"], checkpoints=checkpoints, worker=worker)
                except Exception:
                    metrics["hint"] = ("Prepare the V2-C corpus in Settings and check the Kaggle login’s "
                                       "queue, V2-C table and temporary table permissions.")
                    raise
                if queue.is_access_check(job):
                    metrics["phase"] = ("Kaggle to Render and V2-C database verified" if relay
                                        else "Database and V2-C permissions verified")
                    result = "completed"
                    return
                metrics["phase"] = "Fetching CSV"
            transport.download(engine, job, path)
            metrics["phase"] = "Installing model packages"
            if stop.is_set() or transport.tick(engine, key, dict(metrics), False) == "stop":
                result = "stopped"
                return
            install(role, stop)
            metrics["phase"] = "Loading models"
            if stop.is_set() or transport.tick(engine, key, dict(metrics), False) == "stop":
                result = "stopped"
                return
            devices = serve(role)
            if stop.is_set() or transport.tick(engine, key, dict(metrics), False) == "stop":
                result = "stopped"
                return
            metrics["phase"] = "Starting pipeline"
            if role != "v2c":
                record(job, True)
            running = True
            if transport.tick(engine, key, dict(metrics), True) == "stop":
                result = "stopped"
                return
            if relay:
                relay.build(job, path, metrics)
                result = "completed"
            else:
                result = execute(job, path, metrics, checkpoints=checkpoints)
        except InterruptedError:
            result = "stopped"
        except Exception as exc:
            metrics["error_type"] = type(exc).__name__
        finally:
            done.set()

    threading.Thread(target=work, daemon=True).start()
    deadline = None
    last_report = None
    last_contact = started
    while not done.wait(2):
        now = monotonic()
        state = control.snapshot(role)
        info = state["jobs"][0] if state["jobs"] else state["last"] or {}
        metrics.update(batches=info.get("batches", 0), work=info.get("state"),
                       cpu=psutil.cpu_percent(), ram=psutil.virtual_memory().percent)
        if os.getenv("NEWSREC_COLAB_IMPORT"):
            sample = (metrics.get("phase"), metrics.get("processed", 0), metrics.get("checkpointed", 0))
            if sample != last_report:
                print("NEWSREC_PROGRESS %s | %s processed | %s checkpointed" % sample, flush=True)
                last_report = sample
        try:
            if devices:
                metrics.update(devices(os.environ["WORKER_TOKEN"]))
            if running and role != "v2c":
                metrics.update(record(job))
            action = transport.tick(engine, key, dict(metrics), running)
            last_contact = monotonic()
        except Exception:
            action = "stop" if monotonic() - last_contact > 15 else None
        if action == "stop" or now - started > job["minutes"] * 60 - 30 or info.get("state") == "saving":
            stop.set()
            deadline = deadline or monotonic() + (15 if running else 1)
        try:
            if stop.is_set():
                control.command(role, "save-stop")
            elif action == "pause" and info.get("state") == "working":
                control.command(role, "pause")
            elif action == "run" and info.get("state") in ("paused", "pausing"):
                control.command(role, "resume")
        except ValueError:
            pass
        if deadline is not None and monotonic() >= deadline:
            break
    if stop.is_set() and result != "completed":
        result = "stopped"
    last = control.snapshot(role)["last"]
    if last:
        metrics["batches"] = last["batches"]
    try:
        transport.finish(engine, key, result, dict(metrics))
    except Exception:
        # Direct Stop can terminate the connection before this last write.
        # Never leave the child hanging on non-daemon model threads.
        if not stop.is_set():
            raise
    if os.getenv("NEWSREC_COLAB_IMPORT"):
        print("NEWSREC_PROGRESS", result, flush=True)
        return int(result != "completed")
    return int(result == "failed")


if __name__ == "__main__":
    # Kaggle images can predate Python 3.12.
    if not hasattr(itertools, "batched"):
        def batched(items, n):
            it = iter(items)
            while values := tuple(itertools.islice(it, n)):
                yield values
        itertools.batched = batched
    os.environ["NEWSREC_KAGGLE_CHILD"] = "1"
    os.environ["NEWSREC_NEURAL"] = "1"
    os.environ["REMOTE_MODEL_TOKEN"] = os.environ["WORKER_TOKEN"] = secrets.token_urlsafe(32)
    checkpoints = False
    route = os.getenv("NEWSREC_RELAY_URL", "")
    worker = "b" if route.endswith("/v2c-direct-b") else "a"
    if sys.argv[1] == "v2c" and route.endswith(("/v2c-direct", "/v2c-direct-b")):
        try:
            checkpoints = direct_database(sys.argv[2])
        except Exception:
            os._exit(23)
    try:
        for name in ("DATABASE_URL", "NEWSREC_CACHED_DATABASE_URL"):
            if name in os.environ:
                secure_database(name)
    except Exception:
        os._exit(20)
    # Dedicated child process. A blocked GPU call must not keep a notebook alive
    # through non-daemon model pools after the stop grace period.
    try:
        code = run(*sys.argv[1:], checkpoints=checkpoints, worker=worker)
    except Exception:
        os._exit(21)
    os._exit(code)
