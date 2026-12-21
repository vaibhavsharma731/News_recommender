"""Build optional, generation-bound vector shortlists for a published V2-C archive."""
import argparse
import csv
import hashlib
import tempfile

import numpy as np

from . import DIM, VERSION
from .datasets import scoped
from .ingestion import cursor, recipe, writer


def generation(cur):
    cur.execute("""SELECT snapshot->>'built_at', (snapshot->>'articles')::int
                   FROM live_pipline_v2.state WHERE singleton AND ready AND version=%s
                   AND recipe=%s AND snapshot->>'mode'='c'""", (VERSION, recipe()))
    state = cur.fetchone()
    if not state or not all(state):
        raise ValueError("Publish a compatible V2-C snapshot first")
    return state


def read_vectors(cur):
    cur.execute("""SELECT id, vector_send(embedding) FROM live_pipline_v2.articles
                   ORDER BY id COLLATE "C" """)
    ids = []
    vectors = np.empty((cur.rowcount, DIM), dtype=np.float32)
    for i, (key, raw) in enumerate(cur):
        ids.append(key)
        vectors[i] = np.frombuffer(raw, dtype=">f4", offset=4)
    return ids, vectors


def nearest(vectors, width=41, batch=256):
    """Exhaustive cosine search in blocks, including the source like the SQL LIMIT."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid archive vectors")
    unit = vectors / norms
    k = min(len(unit), width)
    for start in range(0, len(unit), batch):
        scores = unit[start:start + batch] @ unit.T
        ids = np.argpartition(scores, -k, axis=1)[:, -k:].copy()
        values = np.take_along_axis(scores, ids, axis=1)
        yield np.take_along_axis(ids, np.argsort(-values, axis=1), axis=1)
        del scores


def write_rows(stream, ids, rows, built_at):
    # COPY CSV quoting and PostgreSQL array quoting are separate layers.
    quoted = ['"' + key.replace('\\', '\\\\').replace('"', '\\"') + '"' for key in ids]
    output = csv.writer(stream, quoting=csv.QUOTE_ALL)
    for key, neighbors in zip(ids, rows, strict=True):
        output.writerow([key, built_at, "{" + ",".join(quoted[i] for i in neighbors) + "}"])
    stream.seek(0)


def install(cur, stream, built_at, ids, vectors):
    """Verify the entire target even when the calculation ran on a local replica."""
    cur.execute("SET LOCAL lock_timeout='5s'; SELECT singleton FROM live_pipline_v2.state FOR UPDATE")
    if generation(cur) != (built_at, len(ids)):
        raise ValueError("Archive snapshot changed")
    cur.execute("""SELECT id, sha256(substring(vector_send(embedding) FROM 5))
                   FROM live_pipline_v2.articles ORDER BY id COLLATE "C" """)
    if cur.rowcount != len(ids):
        raise ValueError("Archive size changed")
    for (key, digest), expected, vector in zip(cur, ids, vectors, strict=True):
        if key != expected or bytes(digest) != hashlib.sha256(vector.astype(">f4").tobytes()).digest():
            raise ValueError("Archive IDs or embeddings changed")
    # Readers see the old or new set atomically. No writes to articles, state or postings.
    cur.execute("""CREATE TABLE IF NOT EXISTS live_pipline_v2.archive_neighbors (
                       id text PRIMARY KEY, generation text NOT NULL,
                       ids text[] NOT NULL CHECK (cardinality(ids) BETWEEN 1 AND 41)
                   );
                   DELETE FROM live_pipline_v2.archive_neighbors""")
    cur.copy_expert(scoped(cur, """COPY live_pipline_v2.archive_neighbors (id,generation,ids)
                                  FROM STDIN WITH (FORMAT csv)"""), stream, size=512 * 1024)
    if cur.rowcount != len(ids):
        raise ValueError("Incomplete neighbor import")
    cur.execute("ANALYZE live_pipline_v2.archive_neighbors")


def build(engine, dataset):
    with cursor(engine, dataset) as cur:
        built_at, count = generation(cur)
        ids, vectors = read_vectors(cur)
    if len(ids) != count:
        raise ValueError("Unexpected archive size")
    with tempfile.TemporaryFile(mode="w+", encoding="utf8", newline="") as stream:
        rows = (row for block in nearest(vectors) for row in block)
        write_rows(stream, ids, rows, built_at)
        with writer(engine), cursor(engine, dataset) as cur:
            install(cur, stream, built_at, ids, vectors)
    return count


if __name__ == "__main__":
    from db.connection import engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    print("Indexed", build(engine, parser.parse_args().dataset), "articles")
