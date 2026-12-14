"""Small, process-local serving counters. No article IDs or query text are retained."""
from collections import deque
from contextlib import contextmanager
from math import ceil
from threading import Lock
from time import monotonic, time

ROLES = ("precompute", "live", "v2c")
_lock = Lock()
_requests = {role: deque(maxlen=150) for role in ROLES}
_inflight = dict.fromkeys(ROLES, 0)


@contextmanager
def serving(role):
    start = monotonic()
    with _lock:
        _inflight[role] += 1
    outcome = "error"
    try:
        result = {}
        yield result
        outcome = "served" if result.get("count") else "empty"
    finally:
        with _lock:
            _inflight[role] -= 1
            _requests[role].append((time(), (monotonic() - start) * 1000, outcome))


def traffic(role):
    with _lock:
        window = list(_requests[role])
        inflight = _inflight[role]
    timings = sorted(ms for _, ms, outcome in window if outcome != "error")
    return {
        "inflight": inflight, "samples": len(window),
        "last": window[-1][0] if window else None,
        "errors": sum(outcome == "error" for _, _, outcome in window),
        "empty": sum(outcome == "empty" for _, _, outcome in window),
        "within_target": sum(ms <= 500 and outcome == "served" for _, ms, outcome in window),
        "p95_ms": round(timings[ceil(.95 * len(timings)) - 1], 2) if timings else None,
    }
