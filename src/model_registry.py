"""One shared copy of each neural model per process (local or remote cloud GPU)."""
import json
import logging
import threading
import urllib.error
import urllib.parse
import urllib.request
import time
import numpy as np
import requests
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
        self._session = requests.Session()
        self._session.headers.update(_remote_headers(content_type=True))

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
                data = None
                for attempt in range(6):
                    try:
                        resp = self._session.post(f"{self.base_url}/embed", data=payload, timeout=60)
                        resp.raise_for_status()
                        data = resp.json()
                        break
                    except requests.RequestException as exc:
                        if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code < 500 and exc.response.status_code != 429:
                            raise
                        busy = getattr(getattr(exc, "response", None), "status_code", None) == 429
                        if isinstance(exc, requests.ReadTimeout) or attempt >= (5 if busy else 2):
                            raise
                        time.sleep(min(2 ** attempt, 8))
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
            self._remote_broken = not self.strict_remote
            if self.strict_remote:
                response = getattr(e, "response", None)
                reason = f"HTTP {response.status_code}" if response is not None else type(e).__name__
                raise RuntimeError(
                    f"Remote /embed failed ({reason}). Check the worker and retry. CPU fallback is disabled."
                ) from e
            print(f"[ModelRegistry Warning] Remote embedder call failed ({e}). Switching to local model for the rest of this process.")
            return self._get_local().encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
                **kwargs
            )


def _rerank_payload(pairs, microbatch, indexed):
    if not indexed:
        return {"pairs": pairs, "microbatch": microbatch}
    # A source article is usually repeated across dozens of candidates.
    texts = {}
    indices = [[texts.setdefault(text, len(texts)) for text in pair] for pair in pairs]
    return {"texts": list(texts), "indices": indices, "microbatch": microbatch}


class RemoteCrossEncoderClient:
    """Wrapper that proxies .predict() calls to a remote GPU server over HTTP with local fallback."""

    def __init__(self, base_url: str, model_name: str = None, fallback_device=None, strict_remote: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name or config.RERANKER_MODEL
        self.fallback_device = fallback_device
        self.strict_remote = strict_remote
        self.max_length = getattr(config, "RERANK_MAX_LEN", 256)
        self._local_fallback = None
        self.last_used_remote = True
        self._remote_broken = False
        self._session = requests.Session()
        self._session.headers.update(_remote_headers(content_type=True))
        self._timing = {"requests": 0, "roundtrip_ms": 0.0, "server_ms": 0.0}

    def _get_local(self):
        if self._local_fallback is None:
            self._local_fallback = _local_reranker(self.model_name, self.fallback_device)
        return self._local_fallback

    def timing(self) -> dict:
        """Measured HTTP/worker timing for monitoring (never fabricated)."""
        t = dict(self._timing)
        requests = max(int(t.get("requests", 0)), 1)
        pairs = int(t.get("pairs", 0))
        roundtrip = float(t.get("roundtrip_ms", 0.0))
        server = float(t.get("server_ms", 0.0))
        return {
            "http_requests": int(t.get("requests", 0)),
            "http_pairs": pairs,
            "avg_pairs_per_request": round(pairs / requests, 2) if pairs else 0.0,
            "http_roundtrip_ms": round(roundtrip, 1),
            "worker_inference_ms": round(server, 1),
            "network_overhead_ms": round(max(0.0, roundtrip - server), 1),
        }

    def fetch_stats(self, timeout: float = 3.0) -> dict:
        """Best-effort worker /stats snapshot; returns {} when unavailable."""
        try:
            resp = self._session.get(f"{self.base_url}/stats", timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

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
                **kwargs
            )

        try:
            results = []
            # HTTP request size is deliberately separate from the worker's GPU
            # inference microbatch: one large request amortises the round trip,
            # while the worker still runs small, OOM-safe forward passes.
            chunk_size = max(1, int(getattr(config, "PRECOMPUTE_HTTP_PAIRS", 1024)))
            microbatch = max(1, int(getattr(config, "PRECOMPUTE_GPU_MICROBATCH", 128)))
            for i in range(0, len(pairs), chunk_size):
                sub_pairs = pairs[i:i + chunk_size]
                payload = json.dumps(_rerank_payload(sub_pairs, microbatch,
                                                     getattr(self, "indexed_pairs", False))).encode("utf-8")
                for attempt in range(3):
                    try:
                        started = time.perf_counter()
                        resp = self._session.post(f"{self.base_url}/rerank", data=payload, timeout=90)
                        resp.raise_for_status()
                        data = resp.json()
                        break
                    except requests.RequestException as exc:
                        if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code < 500:
                            raise
                        if attempt == 2:
                            raise
                        time.sleep(attempt + 1)
                scores = data.get("logits")
                if not isinstance(scores, list) or len(scores) != len(sub_pairs):
                    raise ValueError("Remote reranker returned an incomplete batch")
                if data.get("device"):
                    self.remote_device = data["device"]
                timing = self._timing
                timing["requests"] += 1
                timing["pairs"] = timing.get("pairs", 0) + len(sub_pairs)
                timing["roundtrip_ms"] += (time.perf_counter() - started) * 1000
                timing["server_ms"] += float(data.get("server_ms") or 0)
                if timing["requests"] % 25 == 0:
                    logging.getLogger(__name__).info(
                        "Remote reranker %d calls: mean roundtrip %.0f ms, worker %.0f ms",
                        timing["requests"], timing["roundtrip_ms"] / timing["requests"],
                        timing["server_ms"] / timing["requests"],
                    )
                results.extend(scores)

            self.last_used_remote = True
            return np.asarray(results, dtype=np.float32)
        except Exception as e:
            self.last_used_remote = False
            self._remote_broken = True
            if self.strict_remote:
                raise RuntimeError(f"Remote reranker failed after retries: {type(e).__name__}: {e}") from e
            print(f"[ModelRegistry Warning] Remote cross-encoder call failed ({e}). Switching to local model for the rest of this process.")
            return self._get_local().predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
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
        client.indexed_pairs = health.get("indexed_pairs") is True
        if verify_remote:
            # /health may be public even when /embed rejects the worker token.
            client.encode(["NewsRec connection check"])
        return client
    if url and _runtime_remote_strict:
        raise ConnectionError("The configured remote worker is offline; local CPU fallback is disabled.")
    return _local_embedder(name, device)


class ServerModels:
    """One explicit activation per server process. CLI model loading stays lazy."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = "off"
        self._generation = 0
        self.embedder = None

    def status(self):
        with self._lock:
            state = self._state if config.USE_NEURAL_MODELS else "disabled"
            model = self.embedder
        backend = device = None
        if state == "ready":
            remote = isinstance(model, RemoteEmbedderClient) and not model._remote_broken
            backend = "remote" if remote else "local"
            device = getattr(model, "remote_device", None) if remote else "cpu"
        return {"state": state, "backend": backend, "device": device}

    def activate(self):
        with self._lock:
            if config.USE_NEURAL_MODELS and self._state in ("off", "error"):
                self._state = "loading"
                generation = self._generation
                threading.Thread(
                    target=self._load, args=(generation,), name="model-activation", daemon=True
                ).start()
        return self.status()

    def configure_remote(self, url: str, role: str = "precompute"):
        """Swap the process to a newly verified notebook worker without a restart."""
        global _runtime_remote_strict
        if role not in {"precompute", "live"}:
            raise ValueError("Worker role must be precompute or live.")
        if role == "live" and config.LIVE_CPU:
            raise ValueError("Live processing uses server CPU (NEWSREC_LIVE_BACKEND=cpu).")
        normalized = normalize_remote_url(url)
        health = verify_remote_worker(normalized, role=role)
        if role == "live":
            config.LIVE_MODEL_URL = normalized
            with _lock:
                _cache.clear()
            return {"state": "ready", "role": role, "remote_url": normalized,
                    "remote_device": health.get("device"), "health": health}
        with self._lock:
            self._generation += 1
            self.embedder = None
            self._state = "off"
            config.REMOTE_MODEL_URL = normalized
            config.PRECOMPUTE_MODEL_URL = normalized
            # Render starts with NEWSREC_NEURAL=0 because it has no local torch.
            # A verified remote worker can safely activate the Precompute route.
            config.USE_NEURAL_MODELS = True
            _runtime_remote_strict = True
        with _lock:
            _cache.clear()
        result = self.activate()
        return {**result, "role": role, "remote_url": normalized, "remote_device": health.get("device")}

    def release_remote(self, role, url, prior):
        """Only restore a URL if this controller still owns the slot."""
        global _runtime_remote_strict
        with self._lock:
            if role == "live" and config.LIVE_MODEL_URL == url:
                config.LIVE_MODEL_URL = prior["url"]
            elif role == "precompute" and config.PRECOMPUTE_MODEL_URL == url:
                self._generation += 1
                self.embedder = None
                self._state = "off"
                config.PRECOMPUTE_MODEL_URL = prior["url"]
                config.REMOTE_MODEL_URL = prior["remote"]
                config.USE_NEURAL_MODELS = prior["neural"]
                _runtime_remote_strict = prior["strict"]
            else:
                return
        with _lock:
            _cache.clear()

    def _load(self, generation: int):
        try:
            model = _build_embedder(config.EMBEDDING_MODEL, config.PRECOMPUTE_MODEL_URL,
                                    device="cpu", verify_remote=True)
        except Exception:
            logging.getLogger(__name__).exception("Model activation failed")
            with self._lock:
                if generation == self._generation:
                    self._state = "error"
        else:
            with self._lock:
                if generation == self._generation:
                    self.embedder = model
                    self._state = "ready"


def worker_status(role: str) -> dict:
    url = config.PRECOMPUTE_MODEL_URL if role == "precompute" else config.LIVE_MODEL_URL
    result = {"role": role, "configured": bool(url), "url": url or None, "online": False}
    if not url:
        result["state"] = "offline"
        return result
    health = _remote_health(url)
    result.update({"online": bool(health), "state": "online" if health else "offline",
                   "device": health.get("device") if health else None,
                   "health": health or None})
    return result

server_models = ServerModels()


def normalize_remote_url(url: str) -> str:
    """Validate a user-supplied notebook worker base URL."""
    normalized = (url or "").strip().rstrip("/")
    # The notebooks print a copyable environment assignment alongside the tunnel.
    for prefix in ("LIVE_MODEL_URL=", "PRECOMPUTE_MODEL_URL=", "REMOTE_MODEL_URL="):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):].strip()
            break
    parsed = urllib.parse.urlsplit(normalized)
    local = config.KAGGLE_CHILD and parsed.hostname == "127.0.0.1" and parsed.scheme == "http"
    if (parsed.scheme != "https" and not local) or not parsed.hostname:
        raise ValueError("Worker URL must be a complete HTTPS URL, for example https://name.trycloudflare.com.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Worker URL must not contain credentials, a query string, or a fragment.")
    if parsed.hostname in {"kaggle.com", "www.kaggle.com"}:
        raise ValueError("Paste the HTTPS tunnel printed by the running notebook. The Kaggle notebook page cannot serve model requests.")
    if parsed.path.rstrip("/") in {"/health", "/embed", "/rerank", "/process", "/docs"}:
        return parsed._replace(path="").geturl()
    return normalized.rstrip("/")


def _worker_reranker_compatible(health: dict, expected_model: str = None) -> bool:
    """Return True unless the remote worker explicitly advertises a different reranker."""
    if not health:
        return False
    expected = expected_model or config.RERANKER_MODEL
    adv_model = health.get("reranker_model")
    if adv_model and adv_model != expected:
        return False
    adv_rev = health.get("reranker_revision")
    if adv_rev and expected == config.RERANKER_MODEL and adv_rev != config.RERANKER_REVISION:
        return False
    return True


def verify_remote_worker(url: str, role: str = "precompute") -> dict:
    """Require worker health, compatible V2 model metadata, and embedding/rerank checks."""
    health = _remote_health(url)
    if not health:
        try:
            req = urllib.request.Request(f"{url}/health", headers=_remote_headers())
            with urllib.request.urlopen(req, timeout=4):
                pass
        except urllib.error.HTTPError as exc:
            raise ValueError(
                f"Kaggle worker /health returned HTTP {exc.code}. Check the notebook tunnel URL and worker server."
            ) from exc
        except Exception as exc:
            raise ValueError(
                "The Kaggle worker is not reachable at /health. Start the notebook and use its current tunnel URL."
            ) from exc
        raise ValueError("Kaggle worker /health did not return a valid ready response.")
    if role == "precompute" and health.get("worker_role") == "live":
        raise ValueError("This is a Live worker. Paste this URL in Live Kaggle worker URL and click Connect live worker.")
    if role == "precompute" and (not health.get("reranker_model") or not _worker_reranker_compatible(health)):
        raise ValueError(
            f"Missing or incompatible remote reranker ({health.get('reranker_model')}). "
            f"Restart the worker with the updated V2 notebook ({config.RERANKER_MODEL})."
        )
    if role == "live" and health.get("worker_role") not in (None, "live"):
        raise ValueError("This URL belongs to a different worker. Use the live embedding notebook URL.")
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
    except urllib.error.HTTPError as exc:
        hint = "Match REMOTE_MODEL_TOKEN on this server to WORKER_TOKEN in Kaggle." if exc.code in (401, 403) else "The Live worker is busy. Check its running batches and retry." if exc.code == 429 else "Check the running notebook and retry."
        raise ValueError(f"Kaggle /embed returned HTTP {exc.code}. {hint}") from exc
    except Exception as exc:
        raise ValueError(
            "The worker answered /health but failed the embedding check. Check its token and model."
        ) from exc
    if role == "live" and config.LIVE_ENTITY_EXTRACTION_ENABLED:
        from src.entities import GLiNERClient
        probe = GLiNERClient(url, cpu_fallback=False)
        try:
            probe.process_batch(["India reported market gains."], ids=["connection-check"])
        except Exception as exc:
            raise ValueError(f"Live BGE and GLiNER connection check failed. {exc}") from exc
        finally:
            probe.close()
    if health.get("reranker_model"):
        rerank_payload = json.dumps({"pairs": [["NewsRec check", "NewsRec connection check"]]}).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{url}/rerank", data=rerank_payload, headers=_remote_headers(content_type=True)
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                rdata = json.loads(resp.read().decode("utf-8"))
            scores = np.asarray(rdata.get("logits", []), dtype=np.float32)
            if scores.shape != (1,) or not np.isfinite(scores).all():
                raise ValueError("incompatible rerank response")
        except Exception as exc:
            raise ValueError(
                "The worker answered /embed but failed the V2 reranker check. Check the notebook /rerank endpoint."
            ) from exc
    return health


def get_embedder(model_name=None, role="precompute"):
    name = model_name or config.EMBEDDING_MODEL
    if role == "precompute" and name == config.EMBEDDING_MODEL and server_models.embedder is not None:
        return server_models.embedder
    url = config.PRECOMPUTE_MODEL_URL if role == "precompute" else config.LIVE_MODEL_URL
    if role == "live" and config.LIVE_CPU:
        return _local_embedder(name, "cpu")
    if role == "live" and url:
        def live_remote():
            health = _remote_health(url)
            if not health:
                raise ConnectionError("The Live Kaggle worker is offline; local CPU fallback is disabled.")
            client = RemoteEmbedderClient(url, name, strict_remote=True)
            client.remote_device = health.get("device")
            return client
        return _get(("embed", role, name, url), live_remote)
    return _get(("embed", role, name, url), lambda: _build_embedder(name, url))


def get_cross_encoder(model_name=None, role="precompute"):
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
                client.indexed_pairs = getattr(embedder, "indexed_pairs", False)
                return client
            return _get(("server_rerank", name, embedder.base_url), remote)
        return _local_reranker(name, "cpu")

    url = config.PRECOMPUTE_MODEL_URL if role == "precompute" else config.LIVE_MODEL_URL
    def build():
        health = _remote_health(url) if url else {}
        if health and _worker_reranker_compatible(health, name):
            client = RemoteCrossEncoderClient(url, name, strict_remote=_runtime_remote_strict)
            client.remote_device = health.get("device")
            client.indexed_pairs = health.get("indexed_pairs") is True
            return client
        if url and _runtime_remote_strict:
            raise ConnectionError("The configured remote worker is offline or incompatible; local CPU fallback is disabled.")
        return _local_reranker(name, None)
    return _get(("rerank", role, name, url), build)
