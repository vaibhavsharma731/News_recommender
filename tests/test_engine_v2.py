import math

import pytest
from sqlalchemy import text

from db.connection import SessionLocal, set_search_path
from db.dataset_repository import DatasetRepository
from db.live_bm25 import ensure_live_bm25, rank_candidates
from src.duplicates import distinct_candidates


def test_copy_filter_keeps_distinct_followup():
    source = {"url": "https://news.example/a?utm_source=home"}
    rows = [{"url": "https://news.example/a"}, {"url": "https://news.example/b"}]
    assert list(distinct_candidates(source, rows, lambda r: r)) == rows[1:]


def test_bm25_matches_hand_calculation_and_updates_transactionally():
    with SessionLocal() as db:
        dataset = DatasetRepository.create_dataset(db, "BM25 regression", pipeline_type="live")
        try:
            schema = dataset["schema_name"]
            set_search_path(db, schema)
            db.execute(text("INSERT INTO articles(id,title) VALUES ('a','rail rail'),('b','road')"))
            ensure_live_bm25(db, schema)
            ensure_live_bm25(db, schema)
            # Repeated headline representation yields lengths 6 and 3, df(rail)=1.
            expected = math.log(2) * 6 * 2.2 / (6 + 1.2 * (.25 + .75 * 6 / 4.5))
            assert rank_candidates(db, ["a", "b"], ["rail"]) == {"a": pytest.approx(expected)}
            db.execute(text("UPDATE articles SET title='rail' WHERE id='b'"))
            assert db.scalar(text("SELECT df FROM bm25_df WHERE term='rail'")) == 2
            db.execute(text("DELETE FROM articles WHERE id='a'"))
            assert db.execute(text("SELECT n,tokens FROM bm25_corpus")).one() == (1, 3)
            db.execute(text("TRUNCATE articles CASCADE"))
            assert db.execute(text("SELECT n,tokens FROM bm25_corpus")).one() == (0, 0)
            assert not rank_candidates(db, ["a"], ["rail"])
        finally:
            db.rollback()
            set_search_path(db, "public")
            DatasetRepository.delete_dataset(db, dataset["id"])
