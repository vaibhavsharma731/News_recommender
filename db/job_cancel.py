"""Cached ingestion cancellation and per-job inference activity."""
from threading import Lock
import config
import numpy as np
from src import compute_control, inference_cache
from sqlalchemy import select
from .models import IngestionJob

REQUESTED = "Cancellation requested"
_models = {}
_lock = Lock()


def check(db, job_id, lock=False):
    query = select(IngestionJob.status, IngestionJob.error).where(IngestionJob.id == job_id)
    if lock:
        query = query.with_for_update()
    if not lock:
        compute_control.boundary(job_id, lambda: db.execute(query).one().error == REQUESTED)
    row = db.execute(query).one()
    if row.status not in ("pending", "processing") or row.error == REQUESTED:
        raise InterruptedError("Upload cancelled and rolled back.")


def model_call(job_id, model, fn, *args, **kwargs):
    with _lock:
        _models[job_id] = model
    try:
        key = None
        if getattr(model, "base_url", "") and not getattr(model, "_remote_broken", False):
            try:
                key = inference_cache.fingerprint(config.get_pipeline_version(), fn.__name__, args, kwargs)
            except (TypeError, ValueError):
                pass
        if key:
            saved = inference_cache.lookup("precompute", key)
            if saved is not None:
                compute_control.batch(job_id, reused=True)
                return saved[0]
        result = fn(*args, **kwargs)
        if key and getattr(model, "last_used_remote", False) and isinstance(result, np.ndarray):
            inference_cache.lookup("precompute", key, (result, None))
        compute_control.batch(job_id)
        return result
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
