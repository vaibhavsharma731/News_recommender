"""Print EXPLAIN (ANALYZE, BUFFERS) for live HNSW, lexical and reverse-link branches."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import text
from db.connection import SessionLocal, resolve_schema, set_search_path
import config
from db.repository import ArticleRepository, live_lexical_query
from src.story_signals import focused_story_query

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--article-id", required=True)
args = parser.parse_args()
with SessionLocal() as db:
    set_search_path(db, resolve_schema(db, args.dataset))
    source = ArticleRepository.get_article(db, args.article_id)
    if not source:
        raise SystemExit("source article not found")
    lexical, rank_arms = focused_story_query(source.story_terms or [])
    queries = {
        "reverse_link": ("EXPLAIN (ANALYZE, BUFFERS) SELECT source_article_id FROM article_links WHERE target_article_id=:id LIMIT 50", {"id": args.article_id}),
    }
    if source.embedding is not None:
        vector = "[" + ",".join(str(float(v)) for v in source.embedding) + "]"
        limit = config.LIVE_BRANCH_LIMIT
        db.execute(text(f"SET LOCAL hnsw.ef_search = {max(40, min(400, limit * 2))}"))
        queries["dense_hnsw"] = ("EXPLAIN (ANALYZE, BUFFERS) SELECT id, 1.0 - (embedding <=> CAST(:v AS vector)) AS score FROM articles WHERE embedding IS NOT NULL AND id <> :exclude ORDER BY embedding <=> CAST(:v AS vector) LIMIT :limit",
                                 {"v": vector, "exclude": source.id, "limit": limit})
    if lexical:
        sql, params = live_lexical_query(db, lexical, rank_arms=rank_arms)
        queries["story_terms_gin"] = ("EXPLAIN (ANALYZE, BUFFERS) " + sql, {
            **params, "exclude": source.id, "section": None, "limit": config.LIVE_BRANCH_LIMIT,
        })
    for name, (sql, params) in queries.items():
        print(f"\n=== {name} ===")
        for row in db.execute(text(sql), params):
            print(row[0])
