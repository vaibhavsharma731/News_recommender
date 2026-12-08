"""Exercise cached publication and cancellation against an isolated PostgreSQL dataset."""
import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
from sqlalchemy import text

from api.editor_routes import cancel_job
from db import job_cancel
from db.connection import SessionLocal, engine, set_search_path, reset_search_path
from db.dataset_repository import DatasetRepository
from db.pipeline import run_ingestion_pipeline
from db.repository import ArticleRepository


class CachedCancellationTests(unittest.TestCase):
    def test_device_during_remote_call_and_fallback(self):
        model = SimpleNamespace(_remote_broken=False, remote_device="cuda:0")

        def inspect():
            self.assertEqual(job_cancel.device("sample"), "gpu")
            model.remote_device = None
            self.assertEqual(job_cancel.device("sample"), "remote_unknown")
            model._remote_broken = True
            model._local_fallback = SimpleNamespace(device="cpu")
            self.assertEqual(job_cancel.device("sample"), "cpu")

        job_cancel.model_call("sample", model, inspect)
        self.assertEqual(job_cancel.device("sample"), "idle")

    def test_forward_and_reverse_rollback(self):
        with SessionLocal() as db:
            dataset = DatasetRepository.create_dataset(db, "Cancel regression", pipeline_type="cached")
        dataset_id, schema = dataset["id"], dataset["schema_name"]

        def cleanup():
            reset_search_path()
            with SessionLocal() as db:
                db.execute(text("DELETE FROM public.execution_records WHERE dataset_id=:ds"), {"ds": dataset_id})
                DatasetRepository.delete_dataset(db, dataset_id)
        self.addCleanup(cleanup)

        def snapshot():
            with engine.connect() as conn:
                return [conn.exec_driver_sql(
                    f"SELECT md5(string_agg(to_jsonb(t)::text, ',' ORDER BY to_jsonb(t)::text)) FROM {schema}.{table} t"
                ).scalar() for table in ("articles", "article_recommendations", "recommendation_candidate_cache")]

        class Encoder:
            device = "cpu"

            def encode(self, texts, **kwargs):
                return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)

        class Ranker:
            model = Encoder()

            def score_pairs(self, source, candidates, **kwargs):
                self_device = job_cancel.device(job)
                assert self_device == "cpu", self_device
                return [.8] * len(candidates)

            def score_pair_batch(self, pairs, **kwargs):
                self_device = job_cancel.device(job)
                assert self_device == "cpu", self_device
                return [.8] * len(pairs)

        original = ArticleRepository.replace_candidate_cache
        for stop_at in ("", "new", "old"):
            job = "qa_" + uuid4().hex
            before = snapshot()
            def write_cache(db, source, rows):
                original(db, source, rows)
                if stop_at and source.startswith(stop_at):
                    self.assertEqual(snapshot(), before)
                    with SessionLocal() as request_db:
                        cancel_job(job, dataset_id, request_db)
                    set_search_path(db, schema)

            with SessionLocal() as db:
                set_search_path(db, schema)
                ArticleRepository.create_job(db, job, "test.csv", reverse_strategy="cached")
            ids = ["old1","old2"] if not stop_at else ["new1","new2"]
            lines = ["id,title,description,body,section"] + [
                f"{i},Delhi rail {i},Rail project in Delhi,Delhi rail line extension,india" for i in ids]
            with patch("db.pipeline.get_embedder", return_value=Encoder()), patch("db.pipeline.Reranker", Ranker), patch.object(ArticleRepository, "replace_candidate_cache", side_effect=write_cache):
                run_ingestion_pipeline(io.StringIO("\n".join(lines)), job, dataset_id=dataset_id)
            with SessionLocal() as db:
                set_search_path(db, schema)
                row = ArticleRepository.get_job(db, job)
                self.assertEqual(row.status, "cancelled" if stop_at else "completed", row.error)
            if stop_at:
                self.assertEqual(snapshot(), before)
            else:
                self.assertTrue(all(snapshot()))
