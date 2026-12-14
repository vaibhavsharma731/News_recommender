"""Admission, monitoring and cleanup for full CSV jobs on Kaggle."""
import codecs
import csv
import hashlib
import io
import os
import re
import secrets
import sys
from datetime import timedelta
from threading import Lock, Thread
from time import time, sleep
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError

from api import kaggle_provider as kaggle
from db import connection as stores, kaggle_queue as queue

_LOCK = Lock()
_ready = None
_watching = set()
_local_power = False
CANCELLED = {"CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}
TERMINAL = {"COMPLETE", "ERROR"} | CANCELLED


def full():
    return os.getenv("NEWSREC_KAGGLE_JOBS") == "1"


def available(role):
    return role != "v2c" or os.getenv("NEWSREC_KAGGLE_V2C") == "1"


def use_relay():
    return os.getenv("NEWSREC_KAGGLE_V2C_RELAY") == "1" and not managed_direct()


def managed_direct():
    return os.getenv("NEWSREC_KAGGLE_V2C_DIRECT") == "1"


def v2c_checkpoints():
    return managed_direct() and os.getenv("NEWSREC_KAGGLE_V2C_CHECKPOINTS", "1") == "1"


def relay_url(direct=False):
    origin = (os.getenv("NEWSREC_DASHBOARD_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").rstrip("/")
    if not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::\d{1,5})?", origin):
        raise HTTPException(409, "Set NEWSREC_DASHBOARD_URL to the public HTTPS API origin.")
    return origin + "/api/admin/control/gpu/jobs/v2c-" + ("direct" if direct else "relay")


def secondary_available():
    if not (full() and available("v2c") and os.getenv("NEWSREC_V2C_ENABLED") == "1"
            and (managed_direct() or use_relay())):
        return False
    try:
        relay_url()
    except HTTPException:
        return False
    return True


def database():
    global _ready
    engine = stores.engine
    with _LOCK:
        if engine is None:
            raise HTTPException(503, "Primary database unavailable")
        if _ready is not engine:
            queue.bootstrap(engine)
            _ready = engine
    return engine


def change_power(enabled, worker=None):
    global _local_power
    if worker == "b" and (not full() or (enabled and not secondary_available())):
        raise HTTPException(409, "Worker B needs Live V2-C full jobs and a public HTTPS API origin.")
    if full():
        queue.switch(database(), enabled, worker)
        if not enabled and managed_direct():
            from api.v2c_direct import cleanup
            cleanup(database(), worker=worker)
    else:
        _local_power = enabled


def close_ingestion(job):
    if job["role"] == "v2c":
        return
    from db.repository import ArticleRepository
    with stores.use_store("cached" if job["split"] else "live"), stores.SessionLocal() as db:
        if queue.fingerprint(stores.active_engine().url) != job["target"]:
            raise queue.Conflict("Database target changed")
        stores.set_search_path(db, stores.resolve_schema(db, job["dataset"]))
        key = "kg-" + job["id"]
        row = ArticleRepository.get_job(db, key)
        if row and row.status in ("pending", "processing"):
            ArticleRepository.update_job(db, key, status="cancelled" if job["command"] == "stop" else "failed",
                                         message="Kaggle session ended before the last batch completed.")
        if "api.server" in sys.modules:
            sys.modules["api.server"].invalidate_dataset_runtime(job["dataset"])


def reconcile_colab(engine, job):
    """Only the notebook owns the runtime. Release the database slot on exit or loss."""
    from api.v2c_direct import cleanup
    key = job["id"]
    with queue.tx(engine) as db:
        row = db.execute(queue.sql_for("a")(f"""
            SELECT finished, result, command, claimed,
                now() >= {queue.CLAIM_DEADLINE_SQL} AS expired,
                now() >= claimed + minutes * interval '1 minute' AS timed_out,
                heartbeat < now() - interval '3 minutes' AS stale
            FROM public.newsrec_runs WHERE id=:key AND confirmed IS NULL FOR UPDATE
        """), {"key": key}).mappings().first()
        if not row:
            return True
        lost = (row["timed_out"] or row["stale"]) if row["claimed"] else row["expired"]
        if not (row["finished"] or row["command"] == "stop" or lost):
            return False
        if not row["finished"]:
            reason = "Colab session expired or disconnected" if row["claimed"] else "Colab pickup deadline expired"
            db.execute(queue.sql_for("a")("""
                UPDATE public.newsrec_runs SET command='stop',
                    result=CASE WHEN command='stop' THEN result ELSE 'failed' END,
                    metrics=CASE WHEN command='stop' THEN metrics
                        ELSE metrics || jsonb_build_object('phase', CAST(:reason AS text)) END
                WHERE id=:key
            """), {"key": key, "reason": reason})
    cleanup(engine, key, "a")
    outcome = row["result"] or ("stopped" if row["command"] == "stop" else "failed")
    queue.finish(engine, key, outcome, provider="COLAB")
    return True


def reconcile(engine, job):
    if job.get("transport") == "colab":
        return reconcile_colab(engine, job)
    worker = job.get("worker", "a")
    sql = queue.sql_for(worker)
    options = {"worker": worker} if worker == "b" else {}
    status = "UNKNOWN"
    if job["version"]:
        try:
            status = kaggle.status(job["role"], job["version"], **options)
        except Exception:
            status = "UNREACHABLE"
    if status in TERMINAL:
        if job["role"] == "v2c" and managed_direct():
            from api.v2c_direct import cleanup
            cleanup(engine, job["id"], worker)
        metrics = None
        if job["claimed"]:
            close_ingestion(job)
        elif job["command"] != "stop" and status not in CANCELLED:
            hint = None
            if status == "ERROR":
                try:
                    hint = kaggle.startup_failure(job["role"], job["version"], **options)
                except Exception:
                    pass  # Losing provider logs must never leave the queue locked.
            metrics = {"phase": "Connecting to the database",
                       "hint": hint or "Kaggle exited before claiming the job. Check the private notebook and primary database."}
        queue.finish(engine, job["id"], "stopped" if job["command"] == "stop" else "failed",
                     metrics=metrics, provider=status, worker=worker)
        return True
    with queue.tx(engine) as db:
        if not job["claimed"] and job["command"] == "run":
            expired = db.execute(sql(f"""UPDATE public.newsrec_runs SET command='stop',
                metrics=jsonb_build_object('hint','Input expired before the worker claimed it.')
                WHERE id=:id AND claimed IS NULL AND confirmed IS NULL AND command='run'
                AND now() >= {queue.CLAIM_DEADLINE_SQL}"""), dict(id=job["id"]))
            if expired.rowcount:
                db.execute(sql("DELETE FROM public.newsrec_payload WHERE run=:id"), dict(id=job["id"]))
        db.execute(sql("UPDATE public.newsrec_runs SET provider=:p WHERE id=:id AND confirmed IS NULL"),
                   dict(id=job["id"], p=status))
    return False


def watch(engine, key, worker):
    try:
        while True:
            try:
                with queue.tx(engine) as db:
                    job = queue.latest(db, worker)
                if not job or job["id"] != key or job["confirmed"]:
                    return
                if reconcile(engine, job):
                    return
                if job.get("transport") != "colab" and not job["version"] and time() - job["created"].timestamp() > job["queue_minutes"] * 60:
                    return
            except Exception:
                # A transient DB/provider outage cannot be interpreted as a release.
                pass
            sleep(10)
    finally:
        with _LOCK:
            _watching.discard(key)


def monitor(engine, job):
    if not job or job.get("confirmed"):
        return
    key = job["id"]
    with _LOCK:
        if key not in _watching:
            _watching.add(key)
            Thread(target=watch, args=(engine, key, job.get("worker", "a")), daemon=True, name="kaggle-status").start()


def job_status(engine, latest):
    monitor(engine, latest)
    if latest:
        job = {k: v for k, v in latest.items() if k not in ("target", "digest")}
        job["check_only"] = queue.is_access_check(job)
        job["claim_deadline"] = job["created"] + timedelta(minutes=job["queue_minutes"])
        if not job["claimed"] and job["provider"] in CANCELLED and job["command"] != "stop":
            job["result"] = "cancelled"
            job["metrics"] = {"hint": "Session cancelled on Kaggle before the worker claimed the job."}
        if job["state"] == "queued" and job["provider"] == "RUNNING":
            job["state"] = "starting"
        if not job["confirmed"] and job["command"] == "stop":
            job["state"] = "stopping"
        if job["state"] == "running" and job["command"] == "pause":
            job["state"] = "paused" if job["metrics"].get("work") == "paused" else "pausing"
        if job.get("transport") == "colab":
            job["notebook"] = None
            return job
        job["notebook"] = f"https://www.kaggle.com/code/{kaggle.owner()}/{kaggle.slug(job['role'], job['worker'])}"
        return job


def status(include_targets=False):
    if not full():
        return dict(full=False, enabled=_local_power, job=None)
    try:
        engine = database()
        with queue.tx(engine) as db:
            data = queue.power(db)
            latest = queue.latest(db)
            secondary = queue.power(db, worker="b")
            from api.v2c_direct import secondary_ready
            secondary["v2c_direct"] = managed_direct() and secondary_ready(db)
            second = queue.latest(db, "b")
        secondary.update(available=secondary_available(), job=job_status(engine, second))
        data.update(full=True, relay_available=secondary_available(), job=job_status(engine, latest), secondary=secondary, v2c=available("v2c"), v2c_relay=use_relay(),
                    v2c_direct=managed_direct(), v2c_checkpoints=v2c_checkpoints())
        if include_targets:
            from db.models import Dataset
            data["targets"] = {}
            data["local_targets"] = [] if reachable(engine.url) else (
                ["live", "precompute"] if use_relay() else ["live", "precompute", "v2c"])
            if data["v2c"]:
                from live_pipline_v2.datasets import catalog
                from live_pipline_v2.ingestion import cursor
                with cursor(engine) as cur:
                    data["targets"]["v2c"] = catalog(cur)
            for role, store in (("live", "live"), ("precompute", "cached")):
                try:
                    with stores.use_store(store), stores.SessionLocal() as db:
                        if role not in data["local_targets"] and not reachable(stores.active_engine().url):
                            data["local_targets"].append(role)
                        data["targets"][role] = [dict(id=d.id, name=d.name) for d in
                            db.query(Dataset).filter_by(pipeline_type=store).order_by(Dataset.name)]
                except SQLAlchemyError:
                    data["targets"][role] = []
        return data
    except (SQLAlchemyError, HTTPException):
        return dict(full=True, enabled=None, job=None, error="Database unreachable. Check Kaggle sessions.")


def validate_file(upload, role):
    from api.editor_routes import MAX_FILE_SIZE, MAX_LIVE_FILE_SIZE
    maximum = {"live": MAX_LIVE_FILE_SIZE, "precompute": MAX_FILE_SIZE, "v2c": 512 * 2**20}[role]
    if not (upload.filename or "").lower().endswith(".csv"):
        raise HTTPException(422, "Choose a .csv file.")
    stream = upload.file
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    try:
        while block := stream.read(2**20):
            if stream.tell() > maximum:
                raise HTTPException(413, f"File exceeds {maximum // 2**20} MB.")
            if b"\x00" in block:
                raise ValueError
            decoder.decode(block)
            digest.update(block)
        decoder.decode(b"", final=True)
        size = stream.tell()
        stream.seek(0)
        header = [s.strip() for s in next(csv.reader([stream.readline(65536).decode("utf-8-sig")], strict=True))]
        if len(header) < 2 or not all(header) or len(header) != len(set(header)) or not stream.read(1):
            raise ValueError
        from src.data_loader import _ID_CANDIDATES, _TITLE_CANDIDATES
        if not set(header).intersection(_TITLE_CANDIDATES):
            raise HTTPException(422, "Expected an article title column.")
        if role == "v2c" and not set(header).intersection(_ID_CANDIDATES):
            raise HTTPException(422, "V2-C requires an article ID column.")
    except (ValueError, StopIteration, csv.Error):
        raise HTTPException(422, "Use a UTF-8 CSV with unique column names and article rows.") from None
    stream.seek(0)
    return size, digest.hexdigest()


def reachable(url):
    return url.host not in {None, "localhost", "127.0.0.1", "::1"}


def article_key(aid):
    return hashlib.blake2b(aid.encode(), digest_size=16).digest()


def article_keys(stream):
    """Use the same ID column order and trimming as the V2-C reader."""
    from src.data_loader import _ID_CANDIDATES
    keys = set()
    reader = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        rows = csv.reader(reader, strict=True)
        header = [s.strip() for s in next(rows)]
        index = next(header.index(c) for c in _ID_CANDIDATES if c in header)
        for row in rows:
            if len(row) != len(header) or not 1 <= len(aid := row[index].strip()) <= 100:
                raise ValueError
            key = article_key(aid)
            if key in keys:
                raise HTTPException(422, "V2-C needs unique article IDs in each CSV.")
            keys.add(key)
        if not keys:
            raise ValueError
    except (ValueError, StopIteration, csv.Error):
        raise HTTPException(422, "Check the V2-C CSV rows and article IDs.") from None
    finally:
        reader.detach()
        stream.seek(0)
    return keys


def submit(role, dataset, batch, minutes, generation, upload, worker="a", transport="auto", queue_minutes=None):
    if worker == "b" and (role != "v2c" or not secondary_available()):
        raise HTTPException(409, "Worker B supports Live V2-C full jobs only.")
    sql = queue.sql_for(worker)
    if not full() or not available(role) or not kaggle.configured():
        raise HTTPException(409, "Enable full Kaggle jobs and this pipeline on the backend first.")
    engine = database()
    with queue.tx(engine) as db:
        gate = queue.power(db, worker=worker)
        from api.v2c_direct import secondary_ready
        can_direct = role == "v2c" and managed_direct() and (worker == "a" or secondary_ready(db))
        if not gate["enabled"] or generation != gate["generation"]:
            raise queue.Conflict("Turn Kaggle on in Settings and refresh before starting.")
    split = role == "precompute" and stores.cached_engine is not None
    colab = transport == "colab"
    if colab and (worker != "a" or role != "v2c" or upload is None or not can_direct):
        raise HTTPException(409, "Colab needs a V2-C CSV and managed direct access on A.")
    if colab:
        batch = min(batch, 64)
    if transport == "auto":
        transport = ("direct" if can_direct else "relay" if role == "v2c" and
                     (worker == "b" or use_relay()) else "manual")
    elif transport not in ("direct", "relay", "colab") or role != "v2c":
        raise HTTPException(422, "Select a V2-C route only for a Live V2-C job.")
    relay, direct = transport == "relay", transport in ("direct", "colab")
    if direct and not can_direct:
        raise HTTPException(409, "Direct RDS is unavailable for this worker. Check the dedicated writer setup.")
    if relay and not secondary_available():
        raise HTTPException(409, "The V2-C HTTPS relay is unavailable.")
    if (relay or direct) and os.getenv("NEWSREC_V2C_ENABLED", "0") != "1":
        raise HTTPException(409, "Enable NEWSREC_V2C_ENABLED=1 and prepare V2-C in Settings.")
    with stores.use_store("cached" if split else "live"):
        target = stores.active_engine().url
        if not relay and not all(map(reachable, (target, engine.url))):
            raise HTTPException(409, "Kaggle cannot reach laptop localhost. Select a reachable database.")
        if role != "v2c":
            from api.editor_routes import _require_idle, _require_live_dataset, _precompute_strategy
            with stores.SessionLocal() as db:
                (_precompute_strategy if role == "precompute" else _require_live_dataset)(db, dataset)
                _require_idle(db, dataset)
    if role == "v2c":
        from live_pipline_v2.datasets import catalog
        from live_pipline_v2.ingestion import cursor
        if dataset != "v2c":
            with cursor(engine) as cur:
                if not any(entry["id"] == dataset for entry in catalog(cur)):
                    raise HTTPException(422, "Choose an existing V2-C database.")
    check_only = upload is None
    if check_only:
        if role != "v2c":
            raise HTTPException(422, "Database checks are available for Live V2-C.")
        size, digest, stream = 0, hashlib.sha256(b"").hexdigest(), io.BytesIO()
    else:
        size, digest = validate_file(upload, role)
        stream = upload.file
    key = uuid4().hex
    fields = dict(id=key, worker=worker, role=role, dataset=dataset, transport=transport,
                  target=queue.fingerprint(target), split=split, batch=batch, minutes=minutes,
                  queue_minutes=30 if check_only else (queue_minutes or (queue.DEFAULT_GPU_WAIT_MINUTES if worker == "a" else 30)),
                  bytes=size, digest=digest)
    keys = article_keys(stream) if role == "v2c" and not check_only else None
    options = {"worker": worker} if worker == "b" else {}
    if relay or direct:
        from deploy.kaggle_job import check_v2c
        url = relay_url(direct) + ("-b" if worker == "b" else "")
        try:
            check_v2c(engine, dataset, worker=worker)
        except Exception:
            raise HTTPException(409, "Check the V2-C corpus and primary database permissions in Settings.") from None
        if direct:
            from api.v2c_direct import prepare
            prepare(engine, worker)
        token = secrets.token_hex(32)
        fields["relay_hash"] = hashlib.sha256((("direct:" if direct else "") + token).encode()).digest()
        options["relay"] = (url, token)
    if colab:
        from api.kaggle_bundle import build
        notebook = build(role, key, False, colab_url=url)
    queue.stage(engine, fields, stream, generation, worker, keys)
    with queue.tx(engine) as db:
        gate = queue.power(db, worker=worker)
        job = queue.latest(db, worker)
    if not gate["enabled"] or gate["generation"] != generation or job["command"] == "stop":
        queue.finish(engine, key, "stopped", provider="NOT_SUBMITTED", worker=worker)
        raise queue.Conflict("Submission cancelled.")
    if colab:
        monitor(engine, fields)
        return dict(id=key, notebook=notebook, pickup_code=token)
    try:
        version = kaggle.submit(role, key, minutes, job=split, check_only=check_only, **options)
    except Exception:
        queue.command(engine, key, "stop", worker)
        monitor(engine, fields)
        raise HTTPException(502, "Submission unconfirmed. Check the private notebook before clearing this run.") from None
    with queue.tx(engine) as db:
        db.execute(sql("""UPDATE public.newsrec_runs SET version=:version,
            state=CASE WHEN state='submitting' THEN 'queued' ELSE state END WHERE id=:id"""),
            dict(id=key, version=version))
    monitor(engine, fields)
    return dict(id=key, version=version)
