"""Live worker /process contract.

Live accepts embedding requests only. V2-C uses the exact token-budgeted
BGE input and separately prepared GLiNER text.  The worker module is executed with
stubbed neural imports (no GPU, no Kaggle installs) so the real request
handlers, batching and ordering logic are exercised end to end in-process.
"""
import os
import json
import sys
import types
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import HTTPException

# Load heavy modules BEFORE any test patches os.path.exists (the worker's
# cloudflared bootstrap check), otherwise torch's DLL discovery breaks.
import torch  # noqa: F401
import uvicorn  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "deploy" / "kaggle_live_worker.py"
# Everything after this marker starts the HTTP server and the tunnel loop.
MARKER = "# Verify real model inference before advertising a tunnel"

DIM = 384


def _fake_vector(text):
    v = np.zeros(DIM, dtype=np.float32)
    for tok in str(text).lower().split():
        v[sum(map(ord, tok)) % DIM] += 1.0
    norm = float(np.linalg.norm(v))
    return v / (norm or 1.0)


class FakeSentenceTransformer:
    def __init__(self, *args, **kwargs):
        self.max_seq_length = 256
        self.calls = []

    def encode(self, texts, batch_size=32, normalize_embeddings=True,
               show_progress_bar=False, **kwargs):
        self.calls.append(list(texts))
        return np.stack([_fake_vector(t) for t in texts])

    def half(self):
        return self

    def float(self):
        return self


class FakeEntityModel:
    def __init__(self):
        self.calls = []

    def batch_predict_entities(self, texts, labels, threshold=0.5, flat_ner=False,
                               multi_label=False, batch_size=32):
        self.calls.append(list(texts))
        return [[{"text": (t.split() or ["x"])[0], "label": "person", "score": 0.9}]
                for t in texts]


    inference = batch_predict_entities


def load_worker(source):
    assert "def process(" in source
    prefix = source.split(MARKER)[0]

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = FakeSentenceTransformer
    fake_st.CrossEncoder = object  # not used by the live worker

    namespace = {"__name__": "kaggle_live_worker_test", "__file__": str(WORKER)}
    with patch.dict(os.environ, {"WORKER_TOKEN": "fixture"}), patch("subprocess.check_call"), \
         patch("os.path.exists", return_value=True), \
         patch.dict(sys.modules, {"sentence_transformers": fake_st}):
        exec(compile(prefix, str(WORKER), "exec"), namespace)
    namespace["TOKEN"] = ""
    if namespace["ENABLE_ENTITIES"]:
        namespace["entity_model"] = FakeEntityModel()
    return namespace


@pytest.fixture(scope="module")
def worker():
    return load_worker(WORKER.read_text(encoding="utf8"))


@pytest.fixture(scope="module")
def v2_worker():
    from api.kaggle_bundle import model_code
    return load_worker(model_code("v2c"))


def test_old_live_worker_disables_entity_requests(worker):
    assert worker["health"]()["entity_model"] is None
    for endpoint, request in (("process", worker["ProcessRequest"](texts=["a"], entities=True)),
                              ("extract", worker["EntityRequest"](texts=["a"]))):
        with pytest.raises(HTTPException) as error:
            worker[endpoint](request)
        assert error.value.status_code == 410


def _embedder(worker):
    return worker["model"]


def test_embed_and_process_produce_equivalent_bge_embeddings(worker):
    texts = [
        "Short headline",
        "A very long headline about the Supreme Court " * 12,
        "Body sentence one. Body sentence two. Body sentence three.",
    ]
    embed_resp = worker["embed"](worker["EmbedRequest"](texts=texts))
    process_resp = worker["process"](worker["ProcessRequest"](
        embedding_texts=texts,
        entity_texts=["completely different entity text " * 8] * len(texts),
        ids=["a", "b", "c"], embed=True, entities=False))
    assert len(embed_resp["vectors"]) == len(process_resp["vectors"]) == 3
    np.testing.assert_allclose(
        np.asarray(embed_resp["vectors"]), np.asarray(process_resp["vectors"]),
        rtol=0.0, atol=1e-6)


def test_process_routes_each_stage_its_own_texts(v2_worker):
    v2_worker["entity_model"].calls.clear()
    _embedder(v2_worker).calls.clear()
    embed_texts = [f"EMBED {i} token-budgeted text" for i in range(4)]
    entity_texts = [f"ENTITY {i} extraction text " * 3 for i in range(4)]
    v2_worker["process"](v2_worker["ProcessRequest"](
        embedding_texts=embed_texts, entity_texts=entity_texts,
        ids=[str(i) for i in range(4)], embed=True, entities=True))
    seen_embed = Counter(t for call in _embedder(v2_worker).calls for t in call)
    seen_entity = Counter(t for call in v2_worker["entity_model"].calls for t in call)
    assert seen_embed == Counter(embed_texts)
    assert seen_entity == Counter(entity_texts)
    assert not set(seen_embed) & set(seen_entity)


def test_article_order_and_ids_are_preserved(worker):
    texts = ["one", "a much longer second text", "third"]
    ids = ["z", "y", "x"]
    resp = worker["process"](worker["ProcessRequest"](
        embedding_texts=texts, entity_texts=["e"] * 3, ids=ids, embed=True, entities=False))
    assert resp["ids"] == ids
    for i, text in enumerate(texts):
        np.testing.assert_allclose(resp["vectors"][i], _fake_vector(text), atol=1e-6)


def test_long_embedding_texts_are_passed_through_untruncated(worker):
    _embedder(worker).calls.clear()
    long_text = ("Headline " + "description sentence. " * 500)[:10000]
    worker["process"](worker["ProcessRequest"](
        embedding_texts=[long_text], entity_texts=["short"], embed=True, entities=False))
    delivered = [t for call in _embedder(worker).calls for t in call]
    assert delivered == [long_text]


def test_extraction_text_includes_title_description_and_body_sentence():
    from src.entities import extraction_text
    title = "A very long headline " * 20
    description = "Description sentence about the case."
    body = "First body sentence. The crucial body sentence mentions Mumbai. Last one."
    text = extraction_text(title, description, body)
    assert text.startswith(title.strip()[:50])
    assert description in text
    assert "The crucial body sentence mentions Mumbai." in text


def test_mismatched_ids_length_is_rejected(v2_worker):
    with pytest.raises(HTTPException) as exc:
        v2_worker["process"](v2_worker["ProcessRequest"](
            embedding_texts=["a", "b"], entity_texts=["x"], ids=["1"], embed=True, entities=True))
    assert exc.value.status_code == 400
    with pytest.raises(HTTPException) as exc:
        v2_worker["process"](v2_worker["ProcessRequest"](
            embedding_texts=["a"], entity_texts=["x", "y"], ids=["1", "2"], embed=True, entities=True))
    assert exc.value.status_code == 400


def test_legacy_single_texts_field_still_works(worker):
    resp = worker["process"](worker["ProcessRequest"](
        texts=["legacy text"], embed=True, entities=False))
    np.testing.assert_allclose(resp["vectors"][0], _fake_vector("legacy text"), atol=1e-6)


def test_worker_token_is_enforced(worker):
    original = worker["TOKEN"]
    worker["TOKEN"] = "secret-token"
    try:
        with pytest.raises(HTTPException) as exc:
            worker["embed"](worker["EmbedRequest"](texts=["x"]), x_worker_token=None)
        assert exc.value.status_code == 401
        with pytest.raises(HTTPException) as exc:
            worker["embed"](worker["EmbedRequest"](texts=["x"]), x_worker_token="wrong")
        assert exc.value.status_code == 401
        ok = worker["embed"](worker["EmbedRequest"](texts=["x"]), x_worker_token="secret-token")
        assert len(ok["vectors"]) == 1
    finally:
        worker["TOKEN"] = original


# ─── Backend client side ────────────────────────────────────────────────────

@pytest.fixture
def client():
    from src.entities import GLiNERClient
    return GLiNERClient("https://worker.example", cpu_fallback=False)


def test_client_sends_independent_text_lists(client, monkeypatch):
    captured = {}

    def post(endpoint, payload, **kwargs):
        captured["body"] = json.loads(payload)
        body = captured["body"]
        return {
            "vectors": np.stack([_fake_vector(t) for t in body["embedding_texts"]]).tolist(),
            "entities": [[] for _ in body["entity_texts"]],
            "ids": body["ids"], "server_ms": 1.0,
        }, 1.0

    monkeypatch.setattr(client, "_post_with_retry", post)
    embed_texts = ["exact text_embed one", "exact text_embed two"]
    entity_texts = ["extraction text one", "extraction text two"]
    out = client.process_batch(embedding_texts=embed_texts, entity_texts=entity_texts,
                               ids=["a", "b"], embed=True, entities=True)
    assert captured["body"]["embedding_texts"] == embed_texts
    assert captured["body"]["entity_texts"] == entity_texts
    assert "texts" not in captured["body"]
    assert captured["body"]["ids"] == ["a", "b"]
    assert out["vectors"].shape == (2, DIM)


def test_client_rejects_partial_vector_batch(client, monkeypatch):
    from src.entities import RemoteEntityWorkerError

    def post(endpoint, payload, **kwargs):
        body = json.loads(payload)
        return {"vectors": [[0.0] * DIM], "entities": [[], []], "ids": body["ids"]}, 1.0

    monkeypatch.setattr(client, "_post_with_retry", post)
    with pytest.raises(RemoteEntityWorkerError):
        client.process_batch(embedding_texts=["a", "b"], entity_texts=["c", "d"],
                             ids=["1", "2"], embed=True, entities=True)


def test_client_rejects_mismatched_ids(client, monkeypatch):
    from src.entities import RemoteEntityWorkerError

    def post(endpoint, payload, **kwargs):
        body = json.loads(payload)
        return {"vectors": np.zeros((2, DIM)).tolist(), "entities": [[], []],
                "ids": list(reversed(body["ids"]))}, 1.0

    monkeypatch.setattr(client, "_post_with_retry", post)
    with pytest.raises(RemoteEntityWorkerError):
        client.process_batch(embedding_texts=["a", "b"], entity_texts=["c", "d"],
                             ids=["1", "2"], embed=True, entities=True)


def test_client_rejects_mismatched_text_counts(client):
    with pytest.raises(ValueError):
        client.process_batch(embedding_texts=["a", "b"], entity_texts=["c"],
                             embed=True, entities=True)


def test_busy_worker_recovers_on_retry(monkeypatch):
    import requests
    from unittest.mock import Mock
    from src.entities import GLiNERClient

    client = GLiNERClient("https://worker.example", cpu_fallback=False)
    busy = requests.Response()
    busy.status_code = 429
    ready = Mock()
    ready.json.return_value = {"entities": [[]]}
    post = Mock(side_effect=[busy, busy, busy, ready])
    monkeypatch.setattr(client, "_http", lambda: Mock(post=post))
    monkeypatch.setattr("src.entities.time.sleep", lambda _: None)
    assert client.extract(["sample"]) == [[]]
    assert post.call_count == 4


def test_explicit_cpu_backend_is_independent_of_precompute(monkeypatch):
    import config
    from api.model_routes import require_live_models
    from src import model_registry

    monkeypatch.setattr(config, "LIVE_CPU", True)
    monkeypatch.setattr(config, "USE_NEURAL_MODELS", False)
    monkeypatch.setattr(config, "PRECOMPUTE_MODEL_URL", "https://other.example")
    monkeypatch.setattr(model_registry, "_local_embedder", lambda name, device: (name, device))
    require_live_models()
    assert model_registry.get_embedder(role="live") == (config.EMBEDDING_MODEL, "cpu")


def test_notebook_restart_closes_its_own_server(worker):
    import ast
    import socket
    import urllib.request
    from urllib.parse import urlsplit

    notebook_path = WORKER.parent / "live_pipeline" / "kaggle_live_worker.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf8"))
    source = "".join(notebook["cells"][1]["source"])
    assert source == WORKER.read_text(encoding="utf8")
    serve = next(n for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef) and n.name == "serve_live_worker")
    ports = []

    def interrupt_tunnel(origin, thread):
        assert thread.is_alive()
        with urllib.request.urlopen(origin + "/health", timeout=3) as response:
            assert json.load(response)["worker_role"] == "live"
        ports.append(urlsplit(origin).port)
        raise KeyboardInterrupt()

    namespace = {**worker, "run_tunnels": interrupt_tunnel}
    exec(compile(ast.Module(body=[serve], type_ignores=[]), str(WORKER), "exec"), namespace)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            namespace["serve_live_worker"]()
        with socket.socket() as probe:
            assert probe.connect_ex(("127.0.0.1", ports[-1])) != 0


def test_embed_waits_for_short_burst(worker, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    slots = threading.BoundedSemaphore(1)
    slots.acquire()
    monkeypatch.setitem(worker, "REQUEST_SLOT", slots)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker["embed"], worker["EmbedRequest"](texts=["probe"]))
        slots.release()
        assert len(future.result(timeout=5)["vectors"]) == 1
    assert slots.acquire(blocking=False)
    slots.release()
