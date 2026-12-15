"""Offline lexical comparison on a fixed pool. This does not replay Live ranking."""
import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import text
from collect import WORK, engine, SessionLocal, Article
from db.live_bm25 import ensure_live_bm25, score_live_pool
from db.repository import ArticleRepository


def top_matches(scores):
    return sorted((aid for aid in scores if scores[aid] > 0),
                  key=lambda aid: (-scores[aid], aid))[:4]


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
    for key in sources:
        article = db.get(Article, key)
        if article is None or not article.story_terms:
            continue
        rows = ArticleRepository.retrieve_live_story_candidates(
            db, embedding=article.embedding, story_terms=article.story_terms,
            story_identifiers=article.story_identifiers or [], source_id=str(article.id),
            focus_lexical=True, as_of=datetime(2026, 12, 7, tzinfo=timezone.utc),
        )
        postgres = {row["id"]: row["lexical_score"] for row in rows}
        scores, status = score_live_pool(db, list(postgres), " ".join(article.story_terms))
        if status == "no_terms_or_candidates":
            continue
        if scores is None:
            raise RuntimeError(f"BM25 scoring failed for {key} ({status})")
        observations.append({
            "source": key, "candidates": list(postgres),
            "postgres": top_matches(postgres), "bm25": top_matches(scores),
        })
    db.rollback()
(WORK / "bm25_lexical_ab.json").write_text(json.dumps(observations))
print("Corpus", corpus_size, "Paired sources", len(observations))
