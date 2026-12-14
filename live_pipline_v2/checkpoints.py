"""Durable inference blocks for managed direct Kaggle jobs. Never read by ranking."""
import csv
from concurrent.futures import ThreadPoolExecutor
from io import TextIOWrapper
from itertools import batched
from tempfile import TemporaryFile

from psycopg2 import sql

from src import compute_control
from .datasets import scoped
from .ingestion import cursor, infer_pending, model_inputs, recipe
from .storage import UPSERT, check_recipe, digest, prepare, refresh_postings

INTERVAL = 10_000


def provision(cur, schema, role):
    """Only the backend creates this table. The notebook gets no DDL privileges."""
    cur.execute(sql.SQL("""
        CREATE TABLE IF NOT EXISTS {schema}.build_checkpoints (
            source text NOT NULL, part integer NOT NULL, saved_at timestamptz NOT NULL DEFAULT now(),
            LIKE {schema}.articles, PRIMARY KEY (source, part, id)
        );
        GRANT SELECT, INSERT, DELETE ON {schema}.build_checkpoints TO {role}
    """).format(schema=sql.Identifier(schema), role=role))


def check_access(cur):
    cur.execute("""SELECT has_table_privilege('live_pipline_v2.build_checkpoints','SELECT')
                      AND has_table_privilege('live_pipline_v2.build_checkpoints','INSERT')
                      AND has_table_privilege('live_pipline_v2.build_checkpoints','DELETE')""")
    if not cur.fetchone()[0]:
        raise PermissionError("Missing V2-C checkpoint privileges")


def _save(engine, dataset, source, part, rows, count, progress):
    # Prepare the same values as normal publication. Stream one COPY, without
    # passing 10,000 vectors through SQL string adaptation or retaining a giant CSV.
    with TemporaryFile() as raw, TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        for row in rows:
            aid, title, url, section, date, evidence, keys, vector, fingerprint, hashed = prepare(row)
            array = "{" + ",".join('"' + k.replace("\\", "\\\\").replace('"', '\\"') + '"'
                                  for k in keys) + "}"
            writer.writerow((source, part, aid, title, url, section, date, evidence.dumps(evidence.adapted),
                             array, vector, fingerprint, hashed))
        stream.seek(0)
        with cursor(engine, dataset) as cur:
            cur.execute("SET LOCAL lock_timeout='5s'")
            cur.execute("DELETE FROM live_pipline_v2.build_checkpoints WHERE source=%s AND part=%s",
                        (source, part))
            cur.copy_expert(scoped(cur, """COPY live_pipline_v2.build_checkpoints
                (source,part,id,title,url,section,published,evidence,keys,embedding,fingerprint,input_hash)
                FROM STDIN WITH (FORMAT CSV)"""), raw, size=256 * 1024)
            if cur.rowcount != len(rows):
                raise RuntimeError("Incomplete V2-C checkpoint")
    # Do not advertise in-flight work as recoverable.
    progress(checkpointed=count)


def _inputs(batches):
    for records in batches:
        compute_control.boundary("v2c")
        yield from model_inputs(records).items()


def stage(engine, dataset, csv_digest, batches, worker, batch_size, progress):
    """Compare one block at a time. The queue has room for just one background COPY."""
    source = digest(["v2c-checkpoint-1", csv_digest, recipe(), INTERVAL])
    seen = staged = resumed = 0
    parts = []
    progress(checkpointed=0, resumed=0, checkpoint_interval=INTERVAL)
    with cursor(engine, dataset) as cur:
        check_access(cur)
        cur.execute("DELETE FROM live_pipline_v2.build_checkpoints WHERE saved_at <= now()-interval '7 days'")
    future = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="v2c-save") as pool:
        for part, block in enumerate(batched(_inputs(batches), INTERVAL)):
            compute_control.boundary("v2c")
            pending = dict(block)
            with cursor(engine, dataset) as cur:
                check_recipe(cur, recipe())
                cur.execute("SELECT id,input_hash FROM live_pipline_v2.articles WHERE id=ANY(%s)",
                            (list(pending),))
                for aid, old in cur.fetchall():
                    if old == pending[aid][0]["input_hash"]:
                        del pending[aid]
                cur.execute("""SELECT id,input_hash FROM live_pipline_v2.build_checkpoints
                               WHERE source=%s AND part=%s""", (source, part))
                saved = dict(cur.fetchall())
            seen += len(block) - len(pending)
            if pending:
                parts.append((part, len(pending)))
                if saved == {aid: data[0]["input_hash"] for aid, data in pending.items()}:
                    if future:
                        future.result()
                    seen += len(pending)
                    resumed += len(pending)
                    staged += len(pending)
                    progress(phase="Reusing saved inference", resumed=resumed, checkpointed=staged)
                else:
                    rows = []
                    for batch in batched(pending.items(), batch_size):
                        compute_control.boundary("v2c")
                        if future and future.done():
                            future.result()
                        progress(phase="Embedding and extracting entities")
                        rows.extend(infer_pending(dict(batch), worker, strict=True))
                        seen += len(batch)
                        staged += len(batch)
                        progress(processed=seen, staged=staged)
                    if future:
                        future.result()
                    future = pool.submit(_save, engine, dataset, source, part, rows, staged, progress)
            progress(phase="Preparing articles", processed=seen, staged=staged)
        if future:
            progress(phase="Finishing checkpoints")
            future.result()
    return source, parts, seen, staged


def publish_saved(cur, source, parts):
    """Promote only verified blocks. Cleanup rolls back with a failed index or clustering step."""
    check_recipe(cur, recipe())
    changed = 0
    for part, expected in parts:
        compute_control.boundary("v2c")
        cur.execute(UPSERT.format(source="""
            SELECT id,title,url,section,published,evidence,keys,embedding,fingerprint,input_hash
            FROM live_pipline_v2.build_checkpoints WHERE source=%s AND part=%s ORDER BY id
        """), (source, part))
        updated = cur.fetchall()
        if len(updated) != expected:
            raise RuntimeError("V2-C checkpoint changed during publication")
        changed += refresh_postings(cur, updated)
    cur.execute("DELETE FROM live_pipline_v2.build_checkpoints WHERE source=%s", (source,))
    return changed
