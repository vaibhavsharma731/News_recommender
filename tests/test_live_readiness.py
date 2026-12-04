"""Startup must not trade live retrieval latency for unused model loading."""
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.server import app
from db.live_readiness import cache_fits


def test_warming_requires_room_for_all_search_relations_and_reserve():
    mb = 1048576
    assert not cache_fits(128 * mb, 1353 * mb)
    assert cache_fits(2048 * mb, 1353 * mb)
    assert not cache_fits(2048 * mb, 1800 * mb)


def test_startup_uses_database_warmup_without_neural_engine():
    with patch("api.server.ensure_schema"), \
         patch("api.server.ArticleRepository.fail_orphaned_jobs", return_value=0), \
         patch("db.live_readiness.prepare_live_search_cache", return_value={"state": "warmed"}) as warm, \
         patch("api.server.reload_engine_from_postgres", side_effect=AssertionError("unused engine loaded")) as reload, \
         patch("src.data_loader.get_reranker_tokenizer", side_effect=AssertionError("unused tokenizer loaded")) as tokenizer:
        with TestClient(app):
            assert app.state.live_search_cache["state"] == "warmed"
        warm.assert_called_once()
        reload.assert_not_called()
        tokenizer.assert_not_called()
