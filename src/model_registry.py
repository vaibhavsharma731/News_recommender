"""One shared copy of each neural model per process (local or remote cloud GPU)."""
import gc
import json
import logging
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
import config

_lock = threading.RLock()
_cache = {}
_runtime_remote_strict = False


def _get(key, factory):
    with _lock:
        if key not in _cache:
            _cache[key] = factory()
        return _cache[key]


def _remote_headers(content_type: bool = False) -> dict:
    """
    Headers for every call to the cloud GPU worker.

    The worker can be reached over a public Cloudflare tunnel, so it optionally
    requires a shared secret. Set ``REMOTE_MODEL_TOKEN`` in .env to the same value as
    the Colab worker's ``WORKER_TOKEN``. When the worker has no token configured this
    header is simply ignored.
    """
    headers = {"User-Agent": "NewsRec-Client"}
    if content_type:
        headers["Content-Type"] = "application/json"
    token = getattr(config, "REMOTE_MODEL_TOKEN", "").strip()
    if token:
        headers["X-Worker-Token"] = token
    return headers


def _local_embedder(name, device):
    def build():
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(name, revision=config.EMBEDDING_REVISION, device=device)
        model.max_seq_length = config.EMBED_MAX_SEQ_LEN
        return model
    return _get(("local_embed", name, device), build)


def _local_reranker(name, device):
    def build():
        from sentence_transformers import CrossEncoder
        return CrossEncoder(name, revision=config.RERANKER_REVISION,
                            max_length=config.RERANK_MAX_LEN, device=device)
    return _get(("local_rerank", name, device), build)


# ─── Remote Cloud GPU Clients ────────────────────────────────────────────────

class RemoteEmbedderClient:
    """Wrapper that proxies .encode() calls to a remote GPU server over HTTP with local fallback."""

    def __init__(self, base_url: str, model_name: str = None, fallback_device=None, strict_remote: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.fallback_device = fallback_device
        self.strict_remote = strict_remote
        self.max_seq_length = getattr(config, "EMBED_MAX_SEQ_LEN", 256)
        self._local_fallback = None
        self.last_used_remote = True
        self._remote_broken = False

    def _get_local(self):
        if self._local_fallback is None:
            self._local_fallback = _local_embedder(self.model_name, self.fallback_device)
        return self._local_fallback

    def encode(self, texts, batch_size: int = 32, normalize_embeddings: bool = True, show_progress_bar: bool = False, **kwargs) -> np.ndarray:
        is_single = isinstance(texts, str)
        batch = [texts] if is_single else list(texts)
        if not batch:
            return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)

        # Once the tunnel has failed, never pay the 120s timeout again for the
        # rest of this process — a dead quick tunnel stays dead.
        if self._remote_broken:
            if self.strict_remote:
                raise RuntimeError("The configured remote embedding worker is unavailable; local CPU fallback is disabled.")
            return self._get_local().encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
                **kwargs
            )

        try:
            results = []
            chunk_size = 128  # Batch network requests to prevent timeout on huge payloads
            for i in range(0, len(batch), chunk_size):
                sub_batch = batch[i:i + chunk_size]
                payload = json.dumps({"texts": sub_batch}).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.base_url}/embed",
                    data=payload,
                    headers=_remote_headers(content_type=True)
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("device"):
                        self.remote_device = data["device"]
                    results.extend(data["vectors"])

            arr = np.asarray(results, dtype=np.float32)
            # Verify dimension to ensure remote worker is not returning incompatible vectors
            if arr.shape != (len(batch), config.EMBEDDING_DIM) or not np.isfinite(arr).all():
                raise ValueError(
                    f"Invalid remote embedding batch {arr.shape}, expected {(len(batch), config.EMBEDDING_DIM)} "
                    f"({self.model_name}). Incompatible remote worker."
                )
            self.last_used_remote = True
            return arr[0] if is_single else arr
        except Exception as e:
            self.last_used_remote = False
            self._remote_broken = True
            if self.strict_remote:
                raise RuntimeError(
                    "The configured remote embedding worker failed; local CPU fallback is disabled."
                ) from e
            print(f"[ModelRegistry Warning] Remote embedder call failed ({e}). Switching to local model for the rest of this process.")
            return self._get_local().encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
                **kwargs
            )


class RemoteCrossEncoderClient:
    """Wrapper that proxies .predict() calls to a remote GPU server over HTTP with local fallback."""

    def __init__(self, base_url: str, model_name: str = None, fallback_device=None, strict_remote: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name or config.RERANKER_MODEL
        self.fallback_device = fallback_device
        self.strict_remote = strict_remote
        self.max_length = getattr(config, "RERANK_MAX_LEN", 512)
        self._local_fallback = None
        self.last_used_remote = True
        self._remote_broken = False

    def _get_local(self):
        if self._local_fallback is None:
            self._local_fallback = _local_reranker(self.model_name, self.fallback_device)
        return self._local_fallback

    def predict(self, pairs, batch_size: int = 32, show_progress_bar: bool = False, activation_fn=None, **kwargs) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)

        if self._remote_broken:
            if self.strict_remote:
                raise RuntimeError("The configured remote reranker is unavailable; local CPU fallback is disabled.")
            return self._get_local().predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                activation_fn=activation_fn,
                **kwargs
            )

        try:
            pair_list = [[p[0], p[1]] for p in pairs]
            results = []
            chunk_size = 128
            for i in range(0, len(pair_list), chunk_size):
                sub_pairs = pair_list[i:i + chunk_size]
                payload = json.dumps({"pairs": sub_pairs}).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.base_url}/rerank",
                    data=payload,
                    headers=_remote_headers(content_type=True)
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("device"):
                        self.remote_device = data["device"]
                    results.extend(data["logits"])

            self.last_used_remote = True
            return np.asarray(results, dtype=np.float32)
        except Exception as e:
            self.last_used_remote = False
            self._remote_broken = True
            if self.strict_remote:
                raise RuntimeError(
                    "The configured remote reranker failed; local CPU fallback is disabled."
                ) from e
            print(f"[ModelRegistry Warning] Remote cross-encoder call failed ({e}). Switching to local model for the rest of this process.")
            return self._get_local().predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                activation_fn=activation_fn,
                **kwargs
            )


def _remote_health(url: str) -> dict:
    """Quick 4-second ping to verify the remote GPU worker is live."""
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health", headers=_remote_headers())
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if data.get("status") == "ok" else {}
    except Exception:
        return {}


# ─── Public Model Accessors ──────────────────────────────────────────────────

def _build_embedder(name, url, device=None, verify_remote=False):
    health = _remote_health(url) if url else {}
    if health:
        client = RemoteEmbedderClient(
            url, name, fallback_device=device, strict_remote=_runtime_remote_strict
        )
        client.remote_device = health.get("device")
        if verify_remote:
            # /health may be public even when /embed rejects the worker token.
            client.encode(["NewsRec connection check"])
        return client
    if url and _runtime_remote_strict:
        raise ConnectionError("The configured remote worker is offline; local CPU fallback is disabled.")
    return _local_embedder(name, device)


class ServerModels:
    """One explicit activation per server process with independent Embedder & Cross-Encoder controls."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = "off"
        self._rerank_state = "unloaded"
        self._generation = 0
        self._embed_busy = 0
        self._rerank_busy = 0
        self._embed_error = None
        self._rerank_error = None
        self.embedder = None
        self.reranker = None

    def status(self):
        """Compact process status preserving exact test contract ({state, backend, device})."""
        with self._lock:
            state = self._state if config.USE_NEURAL_MODELS else "disabled"
            model = self.embedder
        backend = device = None
        if state == "ready":
            remote = isinstance(model, RemoteEmbedderClient) and not model._remote_broken
            backend = "remote" if remote else "local"
            device = getattr(model, "remote_device", None) if remote else "cpu"
        return {"state": state, "backend": backend, "device": device}

    def details(self):
        """Full model lifecycle snapshot for header Model Control & Monitor."""
        with self._lock:
            enabled = bool(config.USE_NEURAL_MODELS)
            raw_emb_state = self._state
            raw_rer_state = self._rerank_state
            emb = self.embedder
            rer = self.reranker
            emb_busy = self._embed_busy
            rer_busy = self._rerank_busy
            emb_err = self._embed_error
            rer_err = self._rerank_error

        def _client_info(model_obj):
            if model_obj is None:
                return None, None, False
            remote = isinstance(model_obj, RemoteEmbedderClient) or isinstance(model_obj, RemoteCrossEncoderClient)
            broken = bool(getattr(model_obj, "_remote_broken", False))
            if remote and not broken:
                return "remote", getattr(model_obj, "remote_device", None) or "cuda", True
            return "local", "cpu", False

        emb_backend, emb_dev, emb_remote = _client_info(emb)
        rer_backend, rer_dev, rer_remote = _client_info(rer)
        if not enabled:
            emb_state = "disabled"
            rer_state = "disabled"
        else:
            emb_state = "busy" if emb_busy > 0 else ("unloaded" if raw_emb_state == "off" else raw_emb_state)
            rer_state = "busy" if rer_busy > 0 else raw_rer_state

        remote_url = (getattr(config, "REMOTE_MODEL_URL", "") or "").strip()
        return {
            "neural_enabled": enabled,
            "state": raw_emb_state if enabled else "disabled",
            "remote_configured": bool(remote_url),
            "remote_reachable": bool(emb_remote or rer_remote),
            "remote_device": emb_dev if emb_remote else (rer_dev if rer_remote else None),
            "embedder": {
                "state": emb_state,
                "model_id": config.EMBEDDING_MODEL,
                "backend": emb_backend if raw_emb_state == "ready" else None,
                "device": emb_dev if raw_emb_state == "ready" else None,
                "active_calls": emb_busy,
                "error": emb_err,
            },
            "reranker": {
                "state": rer_state,
                "model_id": config.RERANKER_MODEL,
                "backend": rer_backend if raw_rer_state == "ready" else None,
                "device": rer_dev if raw_rer_state == "ready" else None,
                "active_calls": rer_busy,
                "error": rer_err,
            },
        }

    def activate(self):
        with self._lock:
            if config.USE_NEURAL_MODELS and self._state in ("off", "error", "unloaded"):
                self._state = "loading"
                self._embed_error = None
                generation = self._generation
                threading.Thread(
                    target=self._load, args=(generation,), name="model-activation", daemon=True
                ).start()
        return self.status()

    def load_reranker(self):
        with self._lock:
            if not config.USE_NEURAL_MODELS:
                return self.details()
            if self._rerank_state in ("unloaded", "error"):
                self._rerank_state = "loading"
                self._rerank_error = None
                generation = self._generation
                threading.Thread(
                    target=self._load_rerank, args=(generation,), name="reranker-activation", daemon=True
                ).start()
        return self.details()

    def unload_embedder(self):
        with self._lock:
            if self._embed_busy > 0:
                raise RuntimeError("Cannot unload embedding model while embedding inference is active.")
            if self._state == "loading":
                self._generation += 1
            self._state = "unloading"
            self.embedder = None
        with _lock:
            for k in [k for k in list(_cache.keys()) if k[0] in ("embed", "local_embed")]:
                _cache.pop(k, None)
        gc.collect()
        cuda = getattr(sys.modules.get("torch"), "cuda", None)
        if cuda is not None and cuda.is_available():
            try:
                cuda.empty_cache()
            except Exception:
                pass
        with self._lock:
            self._state = "off"
            self._embed_error = None
        return self.details()

    def unload_reranker(self):
        with self._lock:
            if self._rerank_busy > 0:
                raise RuntimeError("Cannot unload Cross-Encoder while reranking inference is active.")
            if self._rerank_state == "loading":
                self._generation += 1
            self._rerank_state = "unloading"
            self.reranker = None
        with _lock:
            for k in [k for k in list(_cache.keys()) if k[0] in ("rerank", "server_rerank", "local_rerank")]:
                _cache.pop(k, None)
        gc.collect()
        cuda = getattr(sys.modules.get("torch"), "cuda", None)
        if cuda is not None and cuda.is_available():
            try:
                cuda.empty_cache()
            except Exception:
                pass
        with self._lock:
            self._rerank_state = "unloaded"
            self._rerank_error = None
        return self.details()

    def disconnect_remote(self):
        global _runtime_remote_strict
        with self._lock:
            if self._embed_busy > 0 or self._rerank_busy > 0:
                raise RuntimeError("Wait for active inference tasks to finish before disconnecting worker.")
            self._generation += 1
            config.REMOTE_MODEL_URL = ""
            _runtime_remote_strict = False
            if isinstance(self.embedder, RemoteEmbedderClient):
                self.embedder = None
                self._state = "off"
            if isinstance(self.reranker, RemoteCrossEncoderClient):
                self.reranker = None
                self._rerank_state = "unloaded"
        with _lock:
            for k in [k for k in list(_cache.keys()) if len(k) >= 3 and str(k[2] or "").startswith("http")]:
                _cache.pop(k, None)
        return self.details()

    def configure_remote(self, url: str):
        """Swap the process to a newly verified notebook worker without a restart."""
        global _runtime_remote_strict
        normalized = normalize_remote_url(url)
        health = verify_remote_worker(normalized)
        with self._lock:
            self._generation += 1
            self.embedder = None
            self.reranker = None
            self._state = "off"
            self._rerank_state = "unloaded"
            config.REMOTE_MODEL_URL = normalized
            _runtime_remote_strict = True
        with _lock:
            _cache.clear()
        result = self.activate()
        return {**result, "remote_url": normalized, "remote_device": health.get("device")}

    def _load(self, generation: int):
        try:
            model = _build_embedder(config.EMBEDDING_MODEL, config.REMOTE_MODEL_URL,
                                    device="cpu", verify_remote=True)
        except Exception as exc:
            logging.getLogger(__name__).exception("Model activation failed")
            with self._lock:
                if generation == self._generation:
                    self._state = "error"
                    self._embed_error = str(exc)[:300]
        else:
            with self._lock:
                if generation == self._generation:
                    self.embedder = model
                    self._state = "ready"
                    self._embed_error = None

    def _load_rerank(self, generation: int):
        try:
            url = config.REMOTE_MODEL_URL
            health = _remote_health(url) if url else {}
            if health:
                model = RemoteCrossEncoderClient(url, config.RERANKER_MODEL, strict_remote=_runtime_remote_strict)
                model.remote_device = health.get("device")
            elif url and _runtime_remote_strict:
                raise ConnectionError("Configured remote worker is offline.")
            else:
                model = _local_reranker(config.RERANKER_MODEL, "cpu")
        except Exception as exc:
            logging.getLogger(__name__).exception("Reranker activation failed")
            with self._lock:
                if generation == self._generation:
                    self._rerank_state = "error"
                    self._rerank_error = str(exc)[:300]
        else:
            with self._lock:
                if generation == self._generation:
                    self.reranker = model
                    self._rerank_state = "ready"
                    self._rerank_error = None


server_models = ServerModels()


def normalize_remote_url(url: str) -> str:
    """Validate a user-supplied notebook worker base URL."""
    normalized = (url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(normalized)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Worker URL must be a complete HTTPS URL, for example https://name.trycloudflare.com.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Worker URL must not contain credentials, a query string, or a fragment.")
    return normalized


def verify_remote_worker(url: str) -> dict:
    """Require both worker health and one compatible 384d embedding response."""
    health = _remote_health(url)
    if not health:
        raise ValueError("The Kaggle worker is not reachable at /health. Start the notebook and check the URL.")
    payload = json.dumps({"texts": ["NewsRec connection check"]}).encode("utf-8")
    try:
        req = urllib.request.Request(
            f"{url}/embed", data=payload, headers=_remote_headers(content_type=True)
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vector = np.asarray(data.get("vectors", []), dtype=np.float32)
        if vector.shape != (1, config.EMBEDDING_DIM) or not np.isfinite(vector).all():
            raise ValueError("incompatible embedding response")
    except Exception as exc:
        raise ValueError(
            "The worker answered /health but failed the embedding check. Check its token and model."
        ) from exc
    return health


def get_embedder(model_name=None):
    name = model_name or config.EMBEDDING_MODEL
    if name == config.EMBEDDING_MODEL and server_models.embedder is not None:
        return server_models.embedder
    url = config.REMOTE_MODEL_URL
    return _get(("embed", name, url), lambda: _build_embedder(name, url))


def get_cross_encoder(model_name=None):
    name = model_name or config.RERANKER_MODEL
    embedder = server_models.embedder
    if embedder is not None:
        if isinstance(embedder, RemoteEmbedderClient) and not embedder._remote_broken:
            def remote():
                client = RemoteCrossEncoderClient(
                    embedder.base_url, name, fallback_device="cpu",
                    strict_remote=embedder.strict_remote,
                )
                client.remote_device = embedder.remote_device
                return client
            ce = _get(("server_rerank", name, embedder.base_url), remote)
            if name == config.RERANKER_MODEL and server_models.reranker is None:
                server_models.reranker = ce
                server_models._rerank_state = "ready"
            return ce
        ce = _local_reranker(name, "cpu")
        if name == config.RERANKER_MODEL and server_models.reranker is None:
            server_models.reranker = ce
            server_models._rerank_state = "ready"
        return ce

    url = config.REMOTE_MODEL_URL
    def build():
        health = _remote_health(url) if url else {}
        if health:
            client = RemoteCrossEncoderClient(url, name, strict_remote=_runtime_remote_strict)
            client.remote_device = health.get("device")
            return client
        if url and _runtime_remote_strict:
            raise ConnectionError("The configured remote worker is offline; local CPU fallback is disabled.")
        return _local_reranker(name, None)
    ce = _get(("rerank", name, url), build)
    if name == config.RERANKER_MODEL and server_models.reranker is None:
        server_models.reranker = ce
        server_models._rerank_state = "ready"
    return ce
