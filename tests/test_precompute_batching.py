"""Cross-article rerank batching must not change any recommendation.

The batched route (prepare a group -> one score_pair_batch call -> finalize each
article) is compared against the per-article reference route on the same data
with the same deterministic scoring function.
"""
from unittest.mock import Mock

import numpy as np
import pytest

import config
from db.pipeline import _finalize_article, _prepare_article, _precompute_for_article
from src.retrieval import BM25Index


def _records(n=40):
    rng = np.random.default_rng(11)
    words = ["court", "mumbai", "police", "election", "cricket", "economy", "rain",
             "supreme", "case", "leader", "team", "market"]
    records = []
    for i in range(n):
        title = f"{words[i % len(words)]} {words[(i * 5) % len(words)]} report {i}"
        desc = " ".join(words[(i + j) % len(words)] for j in range(4))
        records.append({
            "id": str(i), "title": title, "description": desc, "body": desc,
            "section": "india", "subsection": "", "date": None, "url": "", "image": "",
            "is_live": False, "premium": False, "page_views": 10, "unique_users": 1,
            "linked_ids": [], "text_embed": f"{title}. {desc}", "text_bm25": f"{title}. {desc}",
            "text_rerank": f"{title}. {desc}", "story_terms_list": [],
            "story_identifiers": [], "story_election_years": [], "story_events": [],
        })
    emb = rng.normal(size=(n, config.EMBEDDING_DIM)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return records, emb


def _score(a, b):
    """Deterministic, order-sensitive stand-in for the cross-encoder."""
    return (len(str(a)) % 7 + len(str(b)) % 5) / 11.0


class PerArticleReranker:
    def score_pairs(self, query, documents, is_search=False, batch_size=32):
        return np.asarray([_score(query, d) for d in documents], dtype=np.float32)


class BatchedReranker:
    def __init__(self):
        self.calls = []

    def score_pair_batch(self, pairs, batch_size=32):
        self.calls.append(len(pairs))
        return np.asarray([_score(a, b) for a, b in pairs], dtype=np.float32)


@pytest.fixture(autouse=True)
def _deterministic(monkeypatch):
    monkeypatch.setattr(config, "BUILD_LIVE_BM25", False)


def _strip(rows):
    return [(r["recommended_article_id"], r["rank"], r["rank_raw"],
             round(float(r["score"]), 9), round(float(r["rerank_score"]), 9),
             round(float(r["boosted_score"]), 9)) for r in rows]


def test_batched_group_matches_per_article_reference():
    records, emb = _records()
    bm25 = BM25Index(records)
    reference_reranker = PerArticleReranker()
    batched_reranker = BatchedReranker()

    reference = {}
    for idx in range(len(records)):
        recs, cands = _precompute_for_article(
            idx, records, bm25, reference_reranker, emb, 10, None,
            config.N_RETRIEVE, config.N_CANDIDATES)
        reference[idx] = (recs, cands)

    group_size = 16
    http_pairs = 1024
    all_positions = list(range(len(records)))
    done = 0
    for group_start in range(0, len(all_positions), group_size):
        group = all_positions[group_start:group_start + group_size]
        prepared_list = [_prepare_article(idx, records, bm25, emb,
                                          config.N_RETRIEVE, config.N_CANDIDATES)
                         for idx in group]
        pending = []
        for pi, prepared in enumerate(prepared_list):
            if prepared is None:
                continue
            for k, c in enumerate(prepared["cands"]):
                pending.append((pi, k, prepared["row"]["text_rerank"],
                                records[c]["text_rerank"]))
        score_map = {}
        for start in range(0, len(pending), http_pairs):
            chunk = pending[start:start + http_pairs]
            scores = batched_reranker.score_pair_batch(
                [(a, b) for (_pi, _k, a, b) in chunk])
            for (pi, k, _a, _b), score in zip(chunk, scores):
                score_map[(pi, k)] = float(score)

        for pi, prepared in enumerate(prepared_list):
            idx = group[pi]
            done += 1
            if prepared is None:
                assert reference[idx] == ([], [])
                continue
            rerank_scores = np.asarray(
                [score_map[(pi, k)] for k in range(len(prepared["cands"]))],
                dtype=np.float32)
            recs, cands = _finalize_article(
                prepared, rerank_scores, records, bm25, emb, 10, None,
                config.get_pipeline_version())
            ref_recs, ref_cands = reference[idx]
            assert cands == ref_cands
            assert _strip(recs) == _strip(ref_recs)

    assert done == len(records)
    # 40 articles * <=40 pairs fit in a handful of 1024-pair requests.
    assert len(batched_reranker.calls) <= 3
    assert sum(batched_reranker.calls) >= 40 * 10


def test_reverse_batches_pairs_across_source_articles():
    from unittest.mock import patch

    from db.pipeline import _reverse_push_cached
    from db.repository import ArticleRepository

    records, emb = _records(8)
    bm25 = BM25Index(records)
    batched = BatchedReranker()

    # Two new articles, each close to a different old article.
    candidate_map = {5: [0], 6: [1]}
    with patch.object(ArticleRepository, "get_candidate_cache", return_value=[]), \
         patch.object(ArticleRepository, "get_precomputed_rows", return_value=[]), \
         patch.object(ArticleRepository, "save_recommendations"), \
         patch.object(ArticleRepository, "replace_candidate_cache"):
        refreshed, reused, scored = _reverse_push_cached(
            None, [5, 6], candidate_map, records, emb, bm25, batched,
            10, None, {"5", "6"}, {str(i): i for i in range(8)})

    assert {r["id"] for r in refreshed} == {"0", "1"}
    assert scored >= 1
    # Both old articles' missing pairs were scored in ONE batched call.
    assert len(batched.calls) == 1
