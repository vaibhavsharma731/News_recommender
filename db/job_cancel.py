"""Cached ingestion cancellation and per-job inference activity."""
from threading import Lock
from sqlalchemy import select
from .models import IngestionJob

REQUESTED = "Cancellation requested"
_models = {}
_lock = Lock()


def check(db, job_id, lock=False):
    query = select(IngestionJob.status, IngestionJob.error).where(IngestionJob.id == job_id)
    if lock:
        query = query.with_for_update()
    row = db.execute(query).one()
    if row.status not in ("pending", "processing") or row.error == REQUESTED:
        raise InterruptedError("Upload cancelled and rolled back.")


def model_call(job_id, model, fn, *args, **kwargs):
    with _lock:
        _models[job_id] = model
    try:
        return fn(*args, **kwargs)
    finally:
        with _lock:
            _models.pop(job_id, None)


def tracked_scorer(job_id, reranker, control, method="score_pairs"):
    score = getattr(reranker, method)

    def run(*args, **kwargs):
        check(control, job_id)
        return model_call(job_id, reranker.model, score, *args, **kwargs)
    return run


def device(job_id):
    with _lock:
        model = _models.get(job_id)
    if model is None:
        return "idle"
    remote = hasattr(model, "_remote_broken")
    if remote and not model._remote_broken:
        value = getattr(model, "remote_device", None)
    else:
        local = model._local_fallback if remote else model
        value = getattr(local, "device", None)
    value = str(value).lower()
    if value.startswith(("cuda", "gpu", "mps", "xpu")):
        return "gpu"
    if value.startswith("cpu"):
        return "cpu"
    return "remote_unknown" if remote and not model._remote_broken else "unknown"
