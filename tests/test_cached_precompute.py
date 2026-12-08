"""Model-free regression checks for isolated cached precomputation.

Run: python -m unittest discover -s tests -p test_cached_precompute.py -v
"""
import unittest
from unittest.mock import patch, Mock

import numpy as np

import config
from db.dataset_repository import DatasetRepository
from db.pipeline import _reverse_push_cached, _rank_and_build
from db.repository import ArticleRepository
from src.scoring import blend
from src.retrieval import BM25Index


class CachedReverseTests(unittest.TestCase):
    def run_reverse(self, cache, stored=None, published="2"):
        records = [{"id": str(i), "title": f"story {i}", "text_rerank": f"text {i}"} for i in range(4)]
        emb = np.array([[1., 0.], [.9, .1], [.8, .2], [.7, .3]], dtype=np.float32)
        bm25 = Mock()
        bm25.scores_for_positions.return_value = {0: 10., 1: 5., 2: 7., 3: 4.}
        reranker = Mock()
        reranker.score_pair_batch.side_effect = lambda pairs, **kw: [.8] * len(pairs)
        captured = {}

        def rank(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return [{"recommended_article_id": published}]

        with patch.object(ArticleRepository, "get_candidate_cache", return_value=cache), \
             patch.object(ArticleRepository, "get_precomputed_rows", return_value=stored or []), \
             patch.object(ArticleRepository, "save_recommendations"), \
             patch.object(ArticleRepository, "replace_candidate_cache") as save_cache, \
             patch("db.pipeline._focused_query", return_value="story"), \
             patch("db.pipeline._rank_and_build", side_effect=rank):
            result = _reverse_push_cached(None, [3], {3: [0]}, records, emb, bm25,
                                          reranker, 1, None, {"3"}, {str(i): i for i in range(4)})
            captured["cache"] = save_cache.call_args.args[2]
        return result, captured, bm25, reranker

    def cache_row(self, candidate="1", score=.7):
        return dict(candidate_article_id=candidate, bm25_score=999., dense_score=.8,
                    rerank_score=score, bm25_rank=1, dense_rank=1, self_bm25=999.,
                    pipeline_version=config.get_pipeline_version())

    def test_reuses_neural_scores_but_refreshes_keyword_scores(self):
        result, captured, bm25, reranker = self.run_reverse([self.cache_row()])
        self.assertEqual(result[1:], (1, 1))
        self.assertEqual([b for _a, b in reranker.score_pair_batch.call_args.args[0]], ["text 3"])
        self.assertEqual(captured["args"][6], {1: 5., 3: 4.})
        self.assertEqual(captured["kwargs"]["self_bm25"], 10.)
        bm25.scores.assert_not_called()

    def test_version_mismatched_fallback_is_rescored(self):
        stored = [dict(recommended_article_id="1", rerank_score=.99, pipeline_version="obsolete")]
        result, _, _, reranker = self.run_reverse([], stored)
        self.assertEqual(result[1:], (0, 2))
        self.assertEqual([b for _a, b in reranker.score_pair_batch.call_args.args[0]], ["text 1", "text 3"])

    def test_historical_ranks_do_not_invent_current_agreement(self):
        _, captured, _, _ = self.run_reverse([self.cache_row()])
        self.assertEqual(captured["args"][9:11], ({}, {}))

    def test_cache_retains_diversity_selected_published_candidate(self):
        with patch.object(config, "N_CANDIDATES", 2):
            _, captured, _, _ = self.run_reverse([self.cache_row(), self.cache_row("2", .01)])
        self.assertEqual(len(captured["cache"]), 2)
        self.assertIn("2", {r["candidate_article_id"] for r in captured["cache"]})

    def test_sparse_scores_preserve_shared_blend(self):
        dense = np.array([0., .7, .8, .9])
        keyword = np.array([0., 3., 5., 7.])
        positions = [1, 3]
        expected = blend([.7, .8], keyword, dense, positions, self_bm25=10.)
        actual = blend([.7, .8], {p: keyword[p] for p in positions},
                       {p: dense[p] for p in positions}, positions, self_bm25=10.)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    def test_sparse_scores_preserve_complete_ranking_and_evidence(self):
        records = [dict(id=str(i), title=title, description=title, body=title,
                        text_bm25=title, text_rerank=title, section="india",
                        subsection="", linked_ids=[], page_views=0, date=None)
                   for i, title in enumerate(["Delhi rail project approved",
                                              "Delhi rail project construction",
                                              "Delhi metro rail expansion"])]
        bm25 = BM25Index(records)
        emb = np.array([[1., 0.], [.8, .6], [.6, .8]], dtype=np.float32)
        positions = [1, 2]
        keywords = bm25.scores("delhi rail")
        dense = emb @ emb[0]
        common = (records[0], positions, np.array([.8, .7]), records, emb, bm25)
        tail = ("delhi rail", {}, {}, 1, None, config.get_pipeline_version())
        expected = _rank_and_build(*common, keywords, dense, *tail, self_bm25=float(keywords[0]))
        actual = _rank_and_build(*common, {p: keywords[p] for p in positions},
                                {p: dense[p] for p in positions}, *tail, self_bm25=float(keywords[0]))
        self.assertEqual(actual, expected)


class DatasetStrategyTests(unittest.TestCase):
    def test_strategy_is_owned_by_dataset(self):
        with patch.object(DatasetRepository, "get_dataset_identity", return_value={"pipeline_type": "cached"}):
            self.assertEqual(DatasetRepository.precompute_strategy(None, "example"), "cached")

    def test_live_and_missing_datasets_rejected(self):
        for identity in [None, {"pipeline_type": "live"}, {"pipeline_type": "precomputed"}]:
            with patch.object(DatasetRepository, "get_dataset_identity", return_value=identity):
                with self.assertRaises(ValueError):
                    DatasetRepository.precompute_strategy(None, "example")


if __name__ == "__main__":
    unittest.main()
