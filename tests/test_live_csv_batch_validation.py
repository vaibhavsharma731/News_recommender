import asyncio
import io
from unittest.mock import Mock

from fastapi import UploadFile

from api import editor_routes


def test_old_ui_batch_is_accepted_and_bounded(monkeypatch, tmp_path):
    started = []

    class FakeThread:
        def __init__(self, *, target, args, daemon):
            self.args = args

        def start(self):
            started.append(self.args)

    monkeypatch.setattr(editor_routes, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(editor_routes, "_require_live_dataset", lambda *_: None)
    monkeypatch.setattr(editor_routes, "_require_idle", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(editor_routes, "resolve_schema", lambda *_: "live_test")
    monkeypatch.setattr(editor_routes, "set_search_path", lambda *_: None)
    monkeypatch.setattr(editor_routes.ArticleRepository, "create_job", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(editor_routes, "_clear_cancel", lambda *_: None)
    monkeypatch.setattr(editor_routes.threading, "Thread", FakeThread)

    file = UploadFile(filename="small.csv", file=io.BytesIO(b"id,title\n1,Example\n"))
    db = Mock()
    result = asyncio.run(editor_routes.upload_live_csv(
        file=file, dataset="live_test", batch_size=1000, db=db))
    assert "pg_advisory_xact_lock" in str(db.execute.call_args.args[0])

    assert result["status"] == "processing"
    assert result["batch_size"] == 256
    assert started[0][-1] == 256
    assert list(tmp_path.glob("*.csv"))
