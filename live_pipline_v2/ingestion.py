"""Bounded, restartable V2 ingestion. Database transactions exclude GPU time."""
from contextlib import contextmanager
from time import monotonic, sleep

import numpy as np
from psycopg2 import sql

import config
from src import compute_control, inference_cache
from . import DIM, VERSION
from .datasets import DEFAULT, DatasetCursor, schema_for
from .storage import check_recipe, digest, publish, timestamp, web_url


@contextmanager
def cursor(engine, dataset=DEFAULT):
    schema = schema_for(dataset)
    with engine.begin() as connection, connection.connection.cursor(cursor_factory=DatasetCursor) as cur:
        cur.dataset_schema = schema
        yield cur


@contextmanager
def writer(engine, *, shared=False):
    """Exclude operator writes while compatible Kaggle workers prepare disjoint rows."""
    suffix = "_shared" if shared else ""
    key = int.from_bytes(b"NewsRec2", "big")
    with engine.connect() as connection:
        locked = connection.exec_driver_sql(f"SELECT pg_try_advisory_lock{suffix}(%s)", (key,)).scalar()
        if not locked:
            raise RuntimeError("Another Live V2 writer is running")
        try:
            connection.commit()
            yield
        finally:
            try:
                connection.exec_driver_sql(f"SELECT pg_advisory_unlock{suffix}(%s)", (key,))
            except Exception:
                connection.invalidate()
                raise


def publication_lock(cur, check_running):
    """Wait cooperatively for the other Kaggle publisher, releasing on commit or rollback."""
    deadline = monotonic() + 900
    while True:
        check_running()
        cur.execute("SELECT pg_try_advisory_xact_lock(%s)", (int.from_bytes(b"NewsPub2", "big"),))
        if cur.fetchone()[0]:
            return
        if monotonic() >= deadline:
            raise TimeoutError("Another V2-C publication is still running")
        sleep(0.5)


def contract():
    return dict(worker_role="live", embed_model=config.EMBEDDING_MODEL,
                embed_revision=config.EMBEDDING_REVISION, embed_dim=DIM,
                entity_model=config.GLINER_MODEL, entity_revision=config.GLINER_REVISION)


def recipe():
    return digest([VERSION, contract(), config.ENTITY_EXTRACTION_VERSION, config.EMBED_TOKEN_BUDGET])


def verify_worker(worker):
    from src.model_registry import verify_remote_worker

    if not worker.base_url:
        raise ValueError("Configure the Live Kaggle worker URL before ingestion")
    health = verify_remote_worker(worker.base_url, role="live")
    for key, expected in contract().items():
        if health.get(key) != expected:
            raise ValueError(f"Live worker mismatch for {key}")
    return health


def model_inputs(records):
    from src.entities import extraction_text

    pending = {}
    for r in records:
        row = {k: r.get(k) for k in ("title", "description", "section", "url", "linked_ids")}
        if image := web_url(r.get("image")):
            row["image"] = image
        row["id"] = str(r["id"]).strip()
        row["date"] = timestamp(r["date"])
        if not row["id"] or not row["title"] or len(row["id"]) > 100:
            raise ValueError("Stable ID and title required")
        text = extraction_text(row["title"], row["description"] or "", r.get("body") or "")
        row["input_hash"] = digest([row, r["text_embed"], text])
        pending[row["id"]] = (row, r["text_embed"], text)
    return pending


def infer(engine, records, worker, *, strict=False, existing=None, dataset=DEFAULT):
    pending = model_inputs(records)
    if existing is None:
        with cursor(engine, dataset) as cur:
            check_recipe(cur, recipe())
            cur.execute("SELECT id,input_hash FROM live_pipline_v2.articles WHERE id=ANY(%s)",
                        (list(pending),))
            prior = cur.fetchall()
    else:
        prior = existing(list(pending))
    for article_id, old in prior:
        if old == pending[article_id][0]["input_hash"]:
            del pending[article_id]
    return infer_pending(pending, worker, strict=strict)


def infer_pending(pending, worker, *, strict):
    if not pending:
        return ()
    rows, embeddings, entities = zip(*pending.values())
    checkpoint = strict and getattr(worker, "base_url", "")
    saved = None
    if checkpoint:
        key = inference_cache.fingerprint(recipe(), [r["input_hash"] for r in rows])
        saved = inference_cache.lookup("v2c", key)
    if saved is not None:
        result = dict(vectors=saved[0], entities=saved[1], ids=list(pending))
    else:
        result = worker.process_batch(embedding_texts=list(embeddings), entity_texts=list(entities),
                                      ids=list(pending))
    if strict and result.get("ids") != list(pending):
        raise ValueError("Worker did not confirm article order")
    for row, vector, names in zip(rows, result["vectors"], result["entities"], strict=True):
        row.update(embedding=vector, entities=names)
    if checkpoint and saved is None and np.shape(result["vectors"]) == (len(rows), DIM):
        inference_cache.lookup("v2c", key, (result["vectors"], result["entities"]))
    compute_control.batch("v2c", reused=saved is not None)
    return rows


def process(engine, records, worker):
    rows = infer(engine, records, worker)
    if not rows:
        return 0
    with cursor(engine) as cur:
        return publish(cur, rows, recipe())


def ingest_csv(engine, path, batch_size=128):
    import pandas as pd
    from src.data_loader import clean_dataframe_live, _ID_CANDIDATES, _resolve_column
    from src.entities import get_entity_extractor

    worker = get_entity_extractor(role="live", fresh=True)
    seen = changed = 0
    try:
        verify_worker(worker)
        for frame in pd.read_csv(path, chunksize=batch_size, dtype=str, keep_default_na=False):
            key = _resolve_column(frame, _ID_CANDIDATES)
            if key is None or not frame[key].str.strip().all():
                raise ValueError("CSV requires a nonempty stable article ID for each row")
            records = clean_dataframe_live(frame.reset_index(drop=True)).to_dict("records")
            changed += process(engine, records, worker)
            seen += len(frame)
    finally:
        worker.close()
    return {"input": seen, "changed": changed}


def import_live(engine, dataset_id, source_revision, batch_size=250):
    """Copy publisher-verified BGE vectors from an existing Live dataset in this DB."""
    if source_revision != config.EMBEDDING_REVISION:
        raise ValueError("Source embedding revision does not match V2")
    with cursor(engine) as cur:
        check_recipe(cur, recipe())
        cur.execute("""SELECT schema_name FROM public.datasets
                       WHERE id=%s AND pipeline_type='live'""", (dataset_id,))
        match = cur.fetchone()
        if not match or not match[0].startswith("ds_live_"):
            raise ValueError("Expected a registered Live dataset ID")
        query = sql.SQL("""
            SELECT a.id,a.title,a.description,a.url,a.section,a.date,a.linked_ids,
                   to_jsonb(a)->>'image' AS image, a.embedding::text AS embedding, (
                       SELECT json_agg(json_build_object('label',label,'entity_key',entity_key)
                                       ORDER BY score DESC,label,entity_key)
                       FROM {}.article_entities e WHERE e.article_id=a.id
                       AND e.extraction_version=%s AND a.entity_signal_version=%s
                       AND a.entity_extraction_status='ok'
                   ) AS entities
            FROM {}.articles a WHERE a.id > %s ORDER BY a.id LIMIT %s
        """).format(sql.Identifier(match[0]), sql.Identifier(match[0]))
    last = ""
    changed = copied = skipped = 0
    version = config.ENTITY_EXTRACTION_VERSION
    while True:
        with cursor(engine) as cur:
            cur.execute(query, (version, version, last, batch_size))
            columns = [c.name for c in cur.description]
            rows = [dict(zip(columns, r)) for r in cur.fetchall()]
        if not rows:
            break
        last = rows[-1]["id"]
        eligible = []
        for row in rows:
            if row["date"] is None or not row["embedding"]:
                skipped += 1
                continue
            row["embedding"] = np.fromstring(row["embedding"][1:-1], sep=",", dtype=np.float32)
            eligible.append(row)
        with cursor(engine) as cur:
            changed += publish(cur, eligible, recipe())
        copied += len(eligible)
    return {"eligible": copied, "changed": changed, "skipped": skipped}
