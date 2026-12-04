"""Incrementally backfill live story metadata without re-embedding articles."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db.connection import SessionLocal, ensure_schema, resolve_schema, set_search_path
from db.repository import ArticleRepository


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--batch-size", type=int, default=500)
args = parser.parse_args()
ensure_schema()
total = 0
with SessionLocal() as db:
    set_search_path(db, resolve_schema(db, args.dataset))
    while True:
        done = ArticleRepository.backfill_story_metadata(db, args.batch_size)
        total += done
        print(f"backfilled={total}")
        if done == 0:
            break
