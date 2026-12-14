"""One local job at a time. Production orchestration should run the build-c CLI."""
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic, time

import anyio
from fastapi import HTTPException

from .build import build_c
from .clustering import rebuild
from .ingestion import cursor, recipe, writer
from .storage import activate, init

log = logging.getLogger(__name__)
MAX_BYTES = 512 * 1024 * 1024
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v2c-build")
_lock = Lock()
_job = {}


def current_job():
    with _lock:
        return _job.copy() or None


def update(**values):
    with _lock:
        _job.update(values, updated=time())


def refresh(engine, dataset):
    with writer(engine), cursor(engine, dataset) as cur:
        cur.execute("SET LOCAL lock_timeout='5s'")
        init(cur, recipe())
        groups = rebuild(cur, "c")
        activate(cur)
        return {"clusters": groups}


def finish(engine, path, batch_size, start, dataset):
    try:
        result = build_c(engine, path, batch_size, update, dataset_id=dataset) if path else refresh(engine, dataset)
    except InterruptedError:
        update(running=False, phase="Stopped", error="Re-upload the same file with the same batch size to reuse saved inference.",
               elapsed_ms=round((monotonic() - start) * 1000))
    except Exception as exc:
        phase = current_job()["phase"]
        log.warning("V2-C compute failed during %s (%s)", phase, type(exc).__name__)
        hint = {"Checking Kaggle": "Check the V2-C notebook, token, model versions and database.",
                "Preparing articles": "Check IDs, publication dates, titles and tokenizer access.",
                "Embedding and extracting entities": "Check worker access, batch size and CSV rows."}
        update(running=False, error=hint.get(phase, "Check the database, locks and available space."),
               elapsed_ms=round((monotonic() - start) * 1000))
    else:
        update(running=False, phase="Complete", result=result,
               elapsed_ms=round((monotonic() - start) * 1000))
    finally:
        if path:
            path.unlink(missing_ok=True)


async def start_job(request, engine, batch_size, refresh_only, dataset="v2c"):
    if not refresh_only and request.headers.get("content-type", "").split(";")[0] != "text/csv":
        raise HTTPException(415, "Upload a UTF-8 CSV")
    with _lock:
        if _job.get("running"):
            raise HTTPException(409, "A V2-C build is running")
        _job.clear()
        now = time()
        _job.update(dataset=dataset, running=True, started=now, updated=now,
                    phase="Grouping events" if refresh_only else "Uploading CSV")
    path = None
    submitted = False
    try:
        if not refresh_only:
            total = 0
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as stream:
                path = Path(stream.name)
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise HTTPException(413, "Use build-c for files above 512 MiB")
                    if b"\x00" in chunk:
                        raise HTTPException(422, "Expected a UTF-8 CSV")
                    await anyio.to_thread.run_sync(stream.write, chunk)
            if not total:
                raise HTTPException(422, "The CSV is empty")
        _executor.submit(finish, engine, path, batch_size, monotonic(), dataset)
        submitted = True
        return current_job()
    finally:
        if not submitted:
            update(running=False, error="Upload interrupted")
            if path:
                path.unlink(missing_ok=True)
