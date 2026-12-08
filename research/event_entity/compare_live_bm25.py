"""Paired local V2 comparison using transactional, disposable PostgreSQL BM25 tables."""
import csv
import json
import statistics
import time
import uuid
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import text
from collect import ROOT, WORK, engine, SessionLocal, Article
import config
from api.server import RecommendRequest, _compute_live_article_recommendations
from db.live_bm25 import ensure_live_bm25

archive = "ds_live_render_demo_120k_d45470"
assert engine.url.host in {"localhost", "::1", "127.0.0.1"}
sources = json.loads((WORK / "sample.json").read_text())[:60]
schema = "ds_ab_" + uuid.uuid4().hex
observations = []
with SessionLocal() as db:
    db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
    db.execute(text(f"CREATE SCHEMA {schema}"))
    db.execute(text(f"""CREATE TABLE {schema}.articles AS
        SELECT id,title,description,story_terms_text,body FROM {archive}.articles"""))
    ensure_live_bm25(db, schema)
    corpus_size = db.scalar(text(f"SELECT n FROM {schema}.bm25_corpus"))
    db.execute(text(f"ALTER TABLE {schema}.articles RENAME TO bm25_inputs"))
    for table in ["articles", "article_story_search"]:
        db.execute(text(f"CREATE VIEW {schema}.{table} AS SELECT * FROM {archive}.{table}"))
    db.execute(text(f"SET LOCAL search_path TO {schema},{archive},public"))
    for table in ["bm25_doc","bm25_df","bm25_corpus"]:
        db.execute(text(f"ANALYZE {schema}.{table}"))
    for idx,key in enumerate(sources):
        article=db.get(Article,key)
        request=RecommendRequest(algorithm="v2",top_k=4,as_of="2026-12-07T00:00:00Z")
        for enabled in ([False,True] if idx%2==0 else [True,False]):
            with patch.object(config,"BUILD_LIVE_BM25",enabled):
                result=_compute_live_article_recommendations(db,request,article,time.perf_counter())
            recs=result["recommendations"]
            observations.append(dict(source=key, enabled=enabled, ids=[r["article"]["id"] for r in recs],
                candidates=result["retrieval_diagnostics"]["candidate_ids"],
                ms=result["timings"]["total_ms"],lex_ms=result["timings"]["stages_ms"]["lexical"],
                bm25_scored=sum(r["evidence"]["bm25_raw"] is not None for r in recs)))
    db.rollback()
(WORK/"bm25_ab.json").write_text(json.dumps(observations))
print("Corpus", corpus_size, "Paired sources", len(sources))
