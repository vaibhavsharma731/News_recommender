"""Synthetic capacity fixture. Only usable in a new local newsrec_probe_* database."""
import re
from datetime import datetime, timedelta, timezone

import numpy as np

from . import DIM
from .storage import activate, init, publish


def build_fixture(engine, count=100_000):
    if (engine.url.host not in ("127.0.0.1", "localhost", "::1")
            or not re.fullmatch(r"newsrec_probe_[0-9a-f]{12}", engine.url.database or "")):
        raise ValueError("Use a fresh local test database")
    with engine.begin() as con, con.connection.cursor() as cur:
        cur.execute("SELECT to_regnamespace('live_pipline_v2'),current_database()")
        if cur.fetchone() != (None, engine.url.database):
            raise ValueError("V2 schema already exists or database mismatch")
        init(cur, "synthetic")
    rng = np.random.default_rng(41)
    base = rng.normal(size=((count + 9) // 10, DIM)).astype(np.float32)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    topics = ["polling", "nominees", "funding", "voters", "campaign",
              "counting", "outcome", "complaints", "recount", "appeals"]
    for offset in range(0, count, 500):
        batch = []
        for i in range(offset, min(count, offset + 500)):
            group = i // 10
            town = f"town{group % 500}"
            unit = f"ward{group}"
            batch.append({
                "id": str(i), "title": f"{town} council {topics[i % 10]} in {unit} elections",
                "section": "cities", "description": f"Municipal report on local {unit} vote",
                "entities": [{"label": "district", "entity_key": town},
                             {"label": "organization", "entity_key": unit}],
                "date": start + timedelta(minutes=i * 5),
                "embedding": base[group] + rng.normal(size=DIM) * 0.52,
            })
        with engine.begin() as con, con.connection.cursor() as cur:
            publish(cur, batch, "synthetic")
        if (offset + len(batch)) % 25000 == 0:
            print("Published", offset + len(batch), flush=True)
    with engine.begin() as con, con.connection.cursor() as cur:
        cur.execute("SET LOCAL maintenance_work_mem='384MB'")
        activate(cur)
