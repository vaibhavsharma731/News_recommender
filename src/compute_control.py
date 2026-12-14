"""Cooperative controls at existing batch boundaries, shared by the three pipelines."""
import re
from functools import wraps
from inspect import signature
from threading import Condition
from time import monotonic

_lock = Condition()
_active = {}
_last = {}
_on_idle = None


def on_idle(callback):
    global _on_idle
    _on_idle = callback


def managed(role):
    def decorate(fn):
        params = signature(fn)

        @wraps(fn)
        def run(*args, **kwargs):
            values = params.bind(*args, **kwargs).arguments
            key = values.get("job_id", role)
            with _lock:
                if key in _active:
                    raise RuntimeError("Another job with the same ID is running")
                now = monotonic()
                _active[key] = dict(role=role, state="working", started=now, updated=now,
                                    batches=0, reused=0, dataset=values.get("dataset_id", "default"))
            try:
                return fn(*args, **kwargs)
            finally:
                with _lock:
                    item = _active.pop(key)
                    item.pop("updated")
                    item["elapsed"] = round(monotonic() - item.pop("started"), 2)
                    item["state"] = "stopped" if item["state"] == "saving" else "ended"
                    _last[role] = item
                    idle = not busy(role)
                if idle and _on_idle:
                    _on_idle(role, item["state"])
        return run
    return decorate


def busy(role):
    with _lock:
        return any(job["role"] == role for job in _active.values())


def snapshot(role):
    with _lock:
        jobs = [dict(j, elapsed=round(monotonic() - j["started"], 1))
                for j in _active.values() if j["role"] == role]
        for job in jobs:
            del job["started"]
            job["age"] = round(monotonic() - job.pop("updated"), 1)
            job.pop("since", None)
        return {"jobs": jobs, "last": _last.get(role)}


def progress(key, processed, total, message):
    """Mirror committed counters, never raw ingestion messages or file names."""
    with _lock:
        job = _active.get(key)
        if not job:
            return
        job.update(processed=processed, total=total, updated=monotonic())
        stage = re.match(r"STAGE:([A-Z_0-9]{1,48})", message or "")
        if stage:
            job["phase"] = stage.group(1).replace("_", " ").title()


def command(role, action):
    with _lock:
        jobs = [j for j in _active.values() if j["role"] == role]
        if not jobs or any(j["state"] == "saving" for j in jobs):
            raise ValueError("No controllable job for this pipeline")
        for job in jobs:
            job["state"] = {"pause": "pausing", "resume": "working", "save-stop": "saving"}[action]
        _lock.notify_all()


def boundary(key, cancelled=None):
    with _lock:
        job = _active.get(key)
        if not job:
            return
        if job["state"] == "pausing":
            job["state"] = "paused"
            job["since"] = monotonic()
        while job["state"] == "paused":
            _lock.wait(1)
            # A long pause would leave the upload transaction holding locks.
            if job["state"] == "paused" and monotonic() - job["since"] > 120:
                job["state"] = "saving"
            if cancelled and job["state"] == "paused":
                # Database polling must not block unrelated pipelines or the admin API.
                _lock.release()
                try:
                    if cancelled():
                        raise InterruptedError("Job cancelled")
                finally:
                    _lock.acquire()
        if job["state"] == "saving":
            raise InterruptedError("Stopped at a batch boundary. Re-run the same input to reuse saved work.")


def batch(key, reused=False):
    with _lock:
        if key in _active:
            _active[key]["batches"] += 1
            _active[key]["updated"] = monotonic()
            _active[key]["reused"] += int(reused)
