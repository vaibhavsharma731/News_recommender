"""Bounded disk checkpoints for remote batch retries. No pickle or source text."""
import hashlib
import json
import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def location():
    default = Path(__file__).resolve().parents[1] / "data" / "cache" / "compute"
    return Path(os.getenv("NEWSREC_CHECKPOINT_DIR") or default)


def fingerprint(*parts):
    encoded = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def lookup(role, key, values=None):
    """Keep up to 1 GiB per pipeline. Database loss only costs recomputation."""
    if os.getenv("NEWSREC_CHECKPOINTS", "1") != "1":
        return None
    try:
        directory = location()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(directory / f"{role}.sqlite3", timeout=1)) as db, db:
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("CREATE TABLE IF NOT EXISTS batches (k TEXT PRIMARY KEY, ts INTEGER, payload BLOB, extra TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS expiry ON batches(ts)")
            cutoff = int(time.time()) - 7*86400
            if values is None:
                row = db.execute("SELECT payload,extra FROM batches WHERE k=? AND ts>?", (key, cutoff)).fetchone()
                if row:
                    shape, extra = json.loads(row[1])
                    return np.frombuffer(row[0], dtype=np.float32).reshape(shape).copy(), extra
            else:
                array, extra = values
                array = np.ascontiguousarray(array, dtype=np.float32)
                if not np.isfinite(array).all():
                    return
                db.execute("DELETE FROM batches WHERE ts<=?", (cutoff,))
                pages = db.execute("PRAGMA page_count").fetchone()[0]
                if pages * db.execute("PRAGMA page_size").fetchone()[0] > 1024**3:
                    free = db.execute("PRAGMA freelist_count").fetchone()[0]
                    if free < pages // 20:
                        db.execute("DELETE FROM batches WHERE rowid IN (SELECT rowid FROM batches ORDER BY ts LIMIT 256)")
                db.execute("INSERT OR REPLACE INTO batches VALUES (?,?,?,?)",
                           (key, int(time.time()), array.tobytes(), json.dumps([array.shape, extra], allow_nan=False)))
    except (sqlite3.Error, OSError, ValueError, TypeError):
        log.warning("Skipping unavailable %s inference checkpoint", role)
    return None
