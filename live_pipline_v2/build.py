"""V2-C builds. Inference runs outside the atomic publication transaction."""
import csv
import json
import os
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import batched
from tempfile import TemporaryFile
from time import perf_counter
from urllib.parse import urlsplit

import config
import numpy as np

from .clustering import rebuild
from . import checkpoints
from .ingestion import cursor, infer, publication_lock, recipe, verify_worker, writer
from .storage import activate, check_writer, init, publish, timestamp


def worker_url():
    return (os.getenv("NEWSREC_V2C_WORKER_URL") or config.LIVE_MODEL_URL or "").strip().rstrip("/")


def connect():
    from src.entities import GLiNERClient

    url = worker_url()
    local = config.KAGGLE_CHILD and urlsplit(url).hostname == "127.0.0.1" and urlsplit(url).scheme == "http"
    if (urlsplit(url).scheme != "https" and not local) or not config.REMOTE_MODEL_TOKEN:
        raise ValueError("Configure the V2-C HTTPS worker and REMOTE_MODEL_TOKEN")
    return GLiNERClient(url, cpu_fallback=False)


def read_csv(path, batch_size):
    import pandas as pd
    from src.data_loader import (_ID_CANDIDATES, _resolve_column, clean_dataframe_live,
                                 get_embedder_tokenizer)

    if get_embedder_tokenizer() is None:
        raise ValueError("V2-C requires the configured BGE tokenizer")
    seen = set()
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = [column.strip() for column in next(reader, [])]
        if not all(header) or len(set(header)) != len(header):
            raise ValueError("Expected unique CSV column names")
        # Link matching and boilerplate detection use nearby rows. Keep their
        # scope independent of the GPU batch size for reproducible retries.
        for block in batched(reader, 512):
            if any(len(r) != len(header) or any("\x00" in v for v in r) for r in block):
                raise ValueError("Expected consistent UTF-8 CSV rows")
            frame = pd.DataFrame(block, columns=header)
            key = _resolve_column(frame, _ID_CANDIDATES)
            if key is None:
                raise ValueError("Expected a CSV with an article ID column and consistent rows")
            frame[key] = frame[key].str.strip()
            for value in frame[key]:
                aid = (value or "").strip()
                if not aid or len(aid) > 100 or aid in seen:
                    raise ValueError("Missing, invalid or repeated article ID")
                seen.add(aid)
            rows = clean_dataframe_live(frame.reset_index(drop=True)).to_dict("records")
            if len(rows) != len(frame):
                raise ValueError("Cleaner dropped articles. Check titles and IDs")
            for row in rows:
                if not row["title"] or len(row["title"]) > 2048:
                    raise ValueError("Missing or invalid title")
                if timestamp(row["date"]) > datetime.now(timezone.utc):
                    raise ValueError("Remove scheduled articles before publishing")
            yield from batched(rows, batch_size)
    if not seen:
        raise ValueError("The CSV contains no articles")


def serialize_row(row):
    return json.dumps(dict(row, date=row["date"].isoformat(),
                           embedding=np.asarray(row["embedding"], dtype=np.float32).tobytes().hex()),
                      allow_nan=False) + "\n"


def staged_rows(stream):
    stream.seek(0)
    for line in stream:
        row = json.loads(line)
        row["embedding"] = np.frombuffer(bytes.fromhex(row["embedding"]), dtype=np.float32)
        yield row


from src import compute_control


@compute_control.managed("v2c")
def build_c(engine, path, batch_size=128, progress=lambda **kw: None, *, dataset_id="v2c",
            checkpoint_digest=None):
    if not 1 <= batch_size <= 512:
        raise ValueError("Use a batch size from 1 to 512")
    started = perf_counter()
    seen = staged = changed = 0
    timings = {}
    last = started

    def phase(name):
        nonlocal last
        now = perf_counter()
        timings[name] = round((now - last) * 1000, 2)
        last = now

    with writer(engine, shared=config.KAGGLE_CHILD), (nullcontext() if checkpoint_digest else
                          TemporaryFile(mode="w+t", encoding="utf-8")) as spool:
        progress(phase="Checking Kaggle")
        worker = connect()
        try:
            health = verify_worker(worker)
            if health.get("v2c_version") != 1:
                raise ValueError("Start the Live V2-C notebook")
            with cursor(engine, dataset_id) as cur:
                cur.execute("SET LOCAL lock_timeout='3s'")
                if config.KAGGLE_CHILD:
                    check_writer(cur, recipe())
                else:
                    init(cur, recipe())
            phase("setup")
            progress(phase="Preparing articles")
            batches = read_csv(path, batch_size)
            if checkpoint_digest:
                source, parts, seen, staged = checkpoints.stage(
                    engine, dataset_id, checkpoint_digest, batches, worker, batch_size, progress)
            else:
                for records in batches:
                    progress(phase="Embedding and extracting entities")
                    compute_control.boundary("v2c")
                    for row in infer(engine, records, worker, strict=True, dataset=dataset_id):
                        spool.write(serialize_row(row))
                        staged += 1
                    seen += len(records)
                    progress(phase="Preparing articles", processed=seen, staged=staged)
        finally:
            worker.close()
        phase("prepare_and_infer")
        compute_control.boundary("v2c")
        with cursor(engine, dataset_id) as cur:
            cur.execute("SET LOCAL lock_timeout='5s'")
            if config.KAGGLE_CHILD:
                progress(phase="Waiting to publish")
                publication_lock(cur, lambda: compute_control.boundary("v2c"))
                check_writer(cur, recipe())
            progress(phase="Publishing articles")
            if checkpoint_digest:
                changed = checkpoints.publish_saved(cur, source, parts)
            else:
                for batch in batched(staged_rows(spool), batch_size):
                    compute_control.boundary("v2c")
                    changed += publish(cur, batch, recipe())
            phase("publish")
            progress(phase="Grouping events")
            groups = rebuild(cur, "c")
            phase("clustering")
            progress(phase="Checking indexes")
            activate(cur, create_index=not config.KAGGLE_CHILD)
            compute_control.boundary("v2c")
        phase("index_and_commit")
    timings["total"] = round((perf_counter() - started) * 1000, 2)
    return dict(input=seen, changed=changed, reused=seen - staged, clusters=groups, timing_ms=timings)
