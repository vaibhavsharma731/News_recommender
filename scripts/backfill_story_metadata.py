"""Incrementally backfill live story metadata without re-embedding articles."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db.connection import SessionLocal, ensure_schema, resolve_schema, set_search_path
from db.repository import ArticleRepository


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", required=True)
parser.add_argument("--batch-size", type=int, default=500)
parser.add_argument("--force", action="store_true", help="Recompute even rows already at current story_signal_version")
parser.add_argument("--build-bm25", action="store_true", help="Also initialize live BM25 statistics tables if absent")
args = parser.parse_args()
ensure_schema()
total = 0
with SessionLocal() as db:
    schema = resolve_schema(db, args.dataset)
    set_search_path(db, schema)
    if args.build_bm25:
        from db.live_bm25 import ensure_live_bm25
        ensure_live_bm25(db, schema)
        db.commit()
    while True:
        done = ArticleRepository.backfill_story_metadata(db, args.batch_size, force=args.force)
        total += done
        print(f"backfilled={total}")
        if done == 0:
            break
