"""NewsRec live worker notebook source.

Paste these cells into a Kaggle notebook.  The worker exposes:

* ``/embed``             BGE-small embeddings - **unchanged contract**
* ``/extract_entities``  GLiNER entity extraction (ingestion only, never live ranking)
* ``/process``           combined embed + entity pass (two GPUs, concurrent)
* ``/health``            open liveness + device/model summary
* ``/stats``             authenticated counters
* ``/diagnostics``       authenticated device / VRAM / benchmark snapshot
* ``/benchmark``         authenticated BGE + GLiNER batch-size sweep
* ``/cancel``            authenticated cooperative cancellation for long batches

Device layout on a T4x2: ``cuda:0`` runs BGE, ``cuda:1`` runs GLiNER.  A
single-GPU or CPU runtime is supported with automatic serialisation.  Live
ranking runs on the API using PostgreSQL search; this worker never ranks and never touches
the experimental XGBoost artifact.  Keep the final cell running.
"""
import concurrent.futures, hmac, json, math, os, queue, re, socket, subprocess, sys, threading, time, urllib.request
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "fastapi", "uvicorn", "sentence-transformers"])
try:
    import gliner  # noqa: F401
    import sentencepiece  # noqa: F401
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                           "gliner==0.2.30", "sentencepiece", "protobuf"])
import numpy as np, torch, uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
ENTITY_MODEL = "urchade/gliner_small-v2.1"
ENTITY_REVISION = "4e091416cf7c3481db542c2a3d26156916f3a47f"
ENTITY_DEFAULT_THRESHOLD = 0.5
EMBED_DEFAULT_BATCH = int(os.getenv("WORKER_EMBED_BATCH", "128"))
ENTITY_DEFAULT_BATCH = int(os.getenv("WORKER_ENTITY_BATCH", "32"))
MAX_TEXTS = int(os.getenv("WORKER_MAX_TEXTS", "512"))
MAX_CONCURRENT = int(os.getenv("WORKER_MAX_CONCURRENT", "2"))
TOKEN = os.getenv("WORKER_TOKEN", "")
try:
    from kaggle_secrets import UserSecretsClient
    TOKEN = TOKEN or (UserSecretsClient().get_secret("WORKER_TOKEN") or "")
except Exception:
    pass

# ─── Devices ────────────────────────────────────────────────────────────────
CUDA = torch.cuda.is_available()
N_GPU = torch.cuda.device_count() if CUDA else 0
EMBED_DEVICE = "cuda:0" if CUDA else "cpu"
ENTITY_DEVICE = "cuda:1" if N_GPU >= 2 else EMBED_DEVICE
SHARED_GPU = EMBED_DEVICE == ENTITY_DEVICE
GPU_NAMES = [torch.cuda.get_device_name(i) for i in range(N_GPU)] if CUDA else []


def vram(device):
    """Return {allocated_mb, reserved_mb, total_mb} for a cuda device, else zeros."""
    if not CUDA or not str(device).startswith("cuda"):
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "total_mb": 0.0}
    idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
    free_b, total_b = torch.cuda.mem_get_info(idx)
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(idx) / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved(idx) / 2**20, 1),
        "total_mb": round(total_b / 2**20, 1),
        "free_mb": round(free_b / 2**20, 1),
    }


# ─── Stats / cancellation ───────────────────────────────────────────────────
class Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = {
            "embed_requests": 0, "embed_texts": 0, "embed_ms": 0.0,
            "entity_requests": 0, "entity_texts": 0, "entity_ms": 0.0,
            "process_requests": 0, "retries": 0, "oom_events": 0,
            "rejected_429": 0, "cancelled": 0, "batches": 0,
            "last_embed_batch": 0, "last_entity_batch": 0,
            "started": time.time(),
        }

    def bump(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if isinstance(v, (int, float)) and k in self.data and isinstance(self.data[k], (int, float)):
                    self.data[k] += v
                else:
                    self.data[k] = v

    def snapshot(self):
        with self.lock:
            out = dict(self.data)
        out["uptime_s"] = round(time.time() - self.data["started"], 1)
        return out


STATS = Counters()
CANCEL = threading.Event()
REQUEST_SLOT = threading.BoundedSemaphore(max(1, MAX_CONCURRENT))
EMBED_LOCK = threading.RLock()
ENTITY_LOCK = EMBED_LOCK if SHARED_GPU else threading.RLock()
BENCHMARK_LOCK = threading.Lock()
LAST_BENCHMARK = {}


def check_cancel():
    if CANCEL.is_set():
        STATS.bump(cancelled=1)
        raise HTTPException(409, "cancelled")


# ─── Models ─────────────────────────────────────────────────────────────────
model = SentenceTransformer(MODEL, revision=REVISION, device=EMBED_DEVICE)
model.max_seq_length = 256

# Mixed precision is enabled only after an embedding-consistency check passes.
FP16_OK = False
if CUDA and os.getenv("WORKER_FP16", "0") == "1":
    try:
        _sample = ["India and the Supreme Court ruled on the new scheme today."] * 2
        with torch.inference_mode():
            _a = np.asarray(model.encode(_sample, normalize_embeddings=True))
        model.half()
        with torch.inference_mode():
            _b = np.asarray(model.encode(_sample, normalize_embeddings=True))
        _diff = float(np.max(np.abs(_a - _b)))
        FP16_OK = _diff < 5e-3
        if not FP16_OK:
            model.float()
        print(f"[Live worker] fp16 consistency diff={_diff:.5f} enabled={FP16_OK}", flush=True)
    except Exception as exc:  # noqa: BLE001
        model.float()
        FP16_OK = False
        print(f"[Live worker] fp16 check failed ({type(exc).__name__}); staying fp32", flush=True)

ENTITY_BATCH_LIVE = int(os.getenv("WORKER_ENTITY_BATCH", "32"))
entity_model = None


def load_entity_model():
    """Lazy GLiNER load so /embed stays healthy even if entity deps are broken."""
    global entity_model
    if entity_model is None:
        with ENTITY_LOCK:
            if entity_model is None:
                from gliner import GLiNER
                loaded = GLiNER.from_pretrained(ENTITY_MODEL, revision=ENTITY_REVISION)
                try:
                    loaded = loaded.to(ENTITY_DEVICE)
                except Exception:
                    pass
                entity_model = loaded
    return entity_model


# ─── Length-aware batching + OOM auto-reduce ────────────────────────────────
def length_batches(texts, batch_size):
    """Yield (original_indices, texts) batched by ascending length for less padding."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    size = max(1, int(batch_size))
    for start in range(0, len(order), size):
        idx = order[start:start + size]
        yield idx, [texts[i] for i in idx]


def _encode_chunk(chunk, batch_size):
    with torch.inference_mode():
        return model.encode(chunk, batch_size=max(1, int(batch_size)),
                            normalize_embeddings=True, show_progress_bar=False)


def _encode_oom(chunk, batch_size):
    try:
        return _encode_chunk(chunk, batch_size)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        STATS.bump(oom_events=1)
        if len(chunk) <= 1 or batch_size <= 1:
            raise
        half = max(1, len(chunk) // 2)
        smaller = max(1, batch_size // 2)
        return np.concatenate([
            _encode_oom(chunk[:half], smaller),
            _encode_oom(chunk[half:], smaller),
        ], axis=0)


def encode_texts(texts, batch_size=None):
    bs = int(batch_size or EMBED_DEFAULT_BATCH)
    out = [None] * len(texts)
    with EMBED_LOCK:
        for idx, chunk in length_batches(texts, bs):
            check_cancel()
            vecs = _encode_oom(chunk, bs)
            for i, v in zip(idx, vecs):
                out[i] = v
    STATS.bump(batches=1, last_embed_batch=len(texts))
    return np.asarray(out, dtype=np.float32)


def _entity_chunk(chunk, batch_size, labels, threshold):
    m = load_entity_model()
    ctx = (torch.autocast("cuda", dtype=torch.float16)
           if (FP16_OK and str(ENTITY_DEVICE).startswith("cuda")) else _nullcontext())
    with torch.inference_mode(), ctx:
        return m.batch_predict_entities(
            list(chunk), list(labels), threshold=float(threshold),
            flat_ner=False, multi_label=False, batch_size=max(1, int(batch_size)))


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _entity_oom(chunk, batch_size, labels, threshold):
    try:
        return _entity_chunk(chunk, batch_size, labels, threshold)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        STATS.bump(oom_events=1)
        if len(chunk) <= 1 or batch_size <= 1:
            raise
        half = max(1, len(chunk) // 2)
        smaller = max(1, batch_size // 2)
        return (_entity_oom(chunk[:half], smaller, labels, threshold)
                + _entity_oom(chunk[half:], smaller, labels, threshold))


def extract_entities(texts, labels, threshold, batch_size=None):
    bs = int(batch_size or ENTITY_BATCH_LIVE)
    out = [None] * len(texts)
    with ENTITY_LOCK:
        for idx, chunk in length_batches(texts, bs):
            check_cancel()
            result = _entity_oom(chunk, bs, labels, threshold)
            for i, entities in zip(idx, result):
                out[i] = list(entities or [])
    STATS.bump(batches=1, last_entity_batch=len(texts))
    return out


# ─── API ────────────────────────────────────────────────────────────────────
app = FastAPI(title="NewsRec Live Worker")


class EmbedRequest(BaseModel):
    texts: list[str]
    batch_size: int | None = None


class EntityRequest(BaseModel):
    texts: list[str]
    ids: list[str] | None = None
    labels: list[str] | None = None
    threshold: float | None = None
    batch_size: int | None = None


class ProcessRequest(BaseModel):
    # Legacy single list (old clients): used for both stages when the
    # stage-specific fields are absent.
    texts: list[str] | None = None
    # Exact token-budgeted BGE input (articles.text_embed).
    embedding_texts: list[str] | None = None
    # Separately prepared GLiNER extraction text.
    entity_texts: list[str] | None = None
    ids: list[str] | None = None
    embed: bool = True
    entities: bool = False
    labels: list[str] | None = None
    threshold: float | None = None
    embed_batch_size: int | None = None
    entity_batch_size: int | None = None


class BenchmarkRequest(BaseModel):
    samples: int = 24
    embed_sizes: list[int] | None = None
    entity_sizes: list[int] | None = None


ENTITY_ALLOWED = {
    "person", "organization", "location", "political party", "company", "product",
    "government scheme", "legislation", "legal case", "sports team", "tournament",
    "date", "acronym", "event",
}


def auth(value):
    if TOKEN and (not value or not hmac.compare_digest(value, TOKEN)):
        raise HTTPException(401, "Invalid X-Worker-Token")


def acquire_inference_slot():
    # Allow short bursts to clear within the client's connection-check timeout.
    if not REQUEST_SLOT.acquire(timeout=8):
        STATS.bump(rejected_429=1)
        raise HTTPException(429, "worker busy", headers={"Retry-After": "3"})


def _limits(texts):
    if not texts:
        raise HTTPException(400, "texts must not be empty")
    if len(texts) > MAX_TEXTS:
        raise HTTPException(413, f"too many texts (max {MAX_TEXTS})")


@app.get("/health")
def health():
    return {
        "status": "ok", "worker_role": "live",
        "provider": DASH_PROVIDER, "device": EMBED_DEVICE, "cuda": CUDA, "gpu_count": N_GPU, "gpu_names": GPU_NAMES,
        "embed_model": MODEL, "embed_revision": REVISION, "embed_dim": 384,
        "entity_model": ENTITY_MODEL, "entity_revision": ENTITY_REVISION,
        "entity_device": ENTITY_DEVICE, "entity_loaded": entity_model is not None,
        "shared_gpu": SHARED_GPU, "fp16": FP16_OK,
        "token_required": bool(TOKEN),
        "embed_batch": EMBED_DEFAULT_BATCH, "entity_batch": ENTITY_BATCH_LIVE,
        "vram": {"embed": vram(EMBED_DEVICE), "entity": vram(ENTITY_DEVICE)},
    }


@app.post("/embed")
def embed(req: EmbedRequest, x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    _limits(req.texts)
    acquire_inference_slot()
    try:
        started = time.perf_counter()
        vectors = encode_texts(req.texts, req.batch_size)
        elapsed = (time.perf_counter() - started) * 1000
        STATS.bump(embed_requests=1, embed_texts=len(req.texts), embed_ms=elapsed)
        return {"vectors": vectors.tolist(), "device": EMBED_DEVICE,
                "server_ms": round(elapsed, 2)}
    finally:
        REQUEST_SLOT.release()


@app.post("/extract_entities")
def extract(req: EntityRequest, x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    _limits(req.texts)
    if req.ids is not None and len(req.ids) != len(req.texts):
        raise HTTPException(400, "ids length must match texts length")
    labels = [str(x) for x in (req.labels or sorted(ENTITY_ALLOWED))]
    labels = [x for x in labels if x in ENTITY_ALLOWED]
    if not labels:
        raise HTTPException(400, "no valid labels")
    threshold = float(req.threshold if req.threshold is not None else ENTITY_DEFAULT_THRESHOLD)
    acquire_inference_slot()
    try:
        started = time.perf_counter()
        entities = extract_entities(req.texts, labels, threshold, req.batch_size)
        elapsed = (time.perf_counter() - started) * 1000
        STATS.bump(entity_requests=1, entity_texts=len(req.texts), entity_ms=elapsed)
        out = {"entities": entities, "device": ENTITY_DEVICE,
               "model": ENTITY_MODEL, "revision": ENTITY_REVISION,
               "threshold": threshold, "server_ms": round(elapsed, 2)}
        if req.ids is not None:
            out["ids"] = req.ids
        return out
    finally:
        REQUEST_SLOT.release()


@app.post("/process")
def process(req: ProcessRequest, x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    # Independent texts per stage: BGE must always see the exact token-budgeted
    # text_embed, while GLiNER sees its own extraction text.
    embedding_texts = req.embedding_texts if req.embedding_texts is not None else req.texts
    entity_texts = req.entity_texts if req.entity_texts is not None else req.texts
    if req.embed:
        _limits(embedding_texts or [])
    if req.entities:
        _limits(entity_texts or [])
    if req.ids is not None:
        if req.embed and embedding_texts is not None and len(embedding_texts) != len(req.ids):
            raise HTTPException(400, "embedding_texts length must match ids length")
        if req.entities and entity_texts is not None and len(entity_texts) != len(req.ids):
            raise HTTPException(400, "entity_texts length must match ids length")
    labels = [str(x) for x in (req.labels or sorted(ENTITY_ALLOWED))]
    labels = [x for x in labels if x in ENTITY_ALLOWED]
    threshold = float(req.threshold if req.threshold is not None else ENTITY_DEFAULT_THRESHOLD)
    acquire_inference_slot()
    try:
        started = time.perf_counter()
        vectors = None
        entities = None

        def do_embed():
            return encode_texts(embedding_texts, req.embed_batch_size)

        def do_entities():
            return extract_entities(entity_texts, labels, threshold, req.entity_batch_size)

        if req.embed and req.entities and not SHARED_GPU:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fv = pool.submit(do_embed)
                fe = pool.submit(do_entities)
                vectors, entities = fv.result(), fe.result()
        else:
            if req.embed:
                vectors = do_embed()
            if req.entities:
                entities = do_entities()
        elapsed = (time.perf_counter() - started) * 1000
        STATS.bump(process_requests=1)
        payload = {"device": {"embed": EMBED_DEVICE, "entity": ENTITY_DEVICE},
                   "concurrent": bool(req.embed and req.entities and not SHARED_GPU),
                   "server_ms": round(elapsed, 2)}
        if vectors is not None:
            payload["vectors"] = vectors.tolist()
        if entities is not None:
            payload["entities"] = entities
        if req.ids is not None:
            payload["ids"] = req.ids
        return payload
    finally:
        REQUEST_SLOT.release()


@app.get("/stats")
def stats(x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    return {"stats": STATS.snapshot(), "vram": {"embed": vram(EMBED_DEVICE),
                                                "entity": vram(ENTITY_DEVICE)},
            "benchmark": LAST_BENCHMARK}


@app.get("/diagnostics")
def diagnostics(x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    return {
        "cuda": CUDA, "gpu_count": N_GPU, "gpu_names": GPU_NAMES,
        "embed_device": EMBED_DEVICE, "entity_device": ENTITY_DEVICE,
        "shared_gpu": SHARED_GPU, "fp16": FP16_OK,
        "embed_batch": EMBED_DEFAULT_BATCH, "entity_batch": ENTITY_BATCH_LIVE,
        "max_texts": MAX_TEXTS, "max_concurrent": MAX_CONCURRENT,
        "vram": {"embed": vram(EMBED_DEVICE), "entity": vram(ENTITY_DEVICE)},
        "stats": STATS.snapshot(), "benchmark": LAST_BENCHMARK,
        "torch": torch.__version__, "entity_loaded": entity_model is not None,
    }


def _synthetic(samples):
    base = ("The Supreme Court heard a case about the new government scheme in "
            "Maharashtra while the cricket tournament continued in Mumbai. ")
    return [base * (1 + (i % 3)) for i in range(max(1, samples))]


@app.post("/benchmark")
def benchmark(req: BenchmarkRequest, x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    if not BENCHMARK_LOCK.acquire(blocking=False):
        raise HTTPException(429, "benchmark already running")
    try:
        texts = _synthetic(req.samples)
        result = {"samples": len(texts), "embed": {}, "entity": {},
                  "embed_device": EMBED_DEVICE, "entity_device": ENTITY_DEVICE,
                  "concurrent": not SHARED_GPU}
        for size in (req.embed_sizes or [64, 128, 256]):
            started = time.perf_counter()
            encode_texts(texts, size)
            ms = (time.perf_counter() - started) * 1000
            result["embed"][str(size)] = {"ms": round(ms, 2),
                                          "texts_per_s": round(len(texts) / max(ms / 1000, 1e-9), 2)}
        labels = sorted(ENTITY_ALLOWED)
        for size in (req.entity_sizes or [16, 32, 64, 128]):
            started = time.perf_counter()
            extract_entities(texts, labels, ENTITY_DEFAULT_THRESHOLD, size)
            ms = (time.perf_counter() - started) * 1000
            result["entity"][str(size)] = {"ms": round(ms, 2),
                                           "texts_per_s": round(len(texts) / max(ms / 1000, 1e-9), 2)}
        result["vram"] = {"embed": vram(EMBED_DEVICE), "entity": vram(ENTITY_DEVICE)}
        LAST_BENCHMARK.clear()
        LAST_BENCHMARK.update(result)
        return result
    finally:
        BENCHMARK_LOCK.release()


@app.post("/cancel")
def cancel(x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    CANCEL.set()
    return {"cancelled": True}


@app.post("/reset_cancel")
def reset_cancel(x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    CANCEL.clear()
    return {"cancelled": False}


# NewsRec dashboard protocol. Keep the shared secret out of notebook output.
from fastapi.middleware.gzip import GZipMiddleware
app.add_middleware(GZipMiddleware, minimum_size=4096, compresslevel=1)
DASH_PROVIDER = "kaggle"
DASH_ROLE = "live"
DASH_RUN = ""
DASH_CALLBACK = ""
DASH_URL = ""
DASH_STOP = threading.Event()
DASH_STARTED = time.time()


def announce_worker(url):
    global DASH_URL
    DASH_URL = url
    if not DASH_CALLBACK:
        return
    import requests
    body = {"role": DASH_ROLE, "run": DASH_RUN, "url": url}
    for delay in (2, 5, 10, 20):
        time.sleep(delay)
        try:
            if requests.post(DASH_CALLBACK, json=body, timeout=45, allow_redirects=False).status_code == 200:
                print("Dashboard connected", flush=True)
                return
        except requests.RequestException:
            pass
    print("Dashboard connection failed. Check the pairing and reachability.", flush=True)


@app.get("/newsrec/proof")
def worker_proof(challenge: str):
    if not TOKEN or not DASH_URL or len(challenge) != 32:
        raise HTTPException(403, "Worker unavailable")
    message = "|".join((DASH_PROVIDER, DASH_ROLE, DASH_RUN, DASH_URL, challenge))
    return {"proof": hmac.new(TOKEN.encode(), message.encode(), "sha256").hexdigest()}


@app.get("/newsrec/metrics")
def worker_metrics(x_worker_token: str | None = Header(None)):
    if not TOKEN or not hmac.compare_digest(x_worker_token or "", TOKEN):
        raise HTTPException(401, "Unauthorized")
    devices = []
    for i in range(N_GPU):
        try:
            usage = torch.cuda.utilization(i)
        except Exception:
            usage = None
        devices.append(dict(name=GPU_NAMES[i], used=round(torch.cuda.memory_allocated(i)/1048576),
                            total=round(torch.cuda.get_device_properties(i).total_memory/1048576),
                            usage=usage))
    return {"devices": devices, "uptime": round(time.time() - DASH_STARTED)}


@app.post("/newsrec/stop")
def worker_stop(run: str, x_worker_token: str | None = Header(None)):
    if not TOKEN or not hmac.compare_digest(x_worker_token or "", TOKEN) or not DASH_RUN or run != DASH_RUN:
        raise HTTPException(403, "Session mismatch")
    DASH_STOP.set()
    return {"stopping": True}


# Verify real model inference before advertising a tunnel or accepting CSV batches.
print("Warming up BGE and GLiNER before opening the live tunnel...", flush=True)
if not TOKEN.strip():
    raise RuntimeError("Attach WORKER_TOKEN in Kaggle Secrets")
_warmup_text = ["India reported market gains."]
encode_texts(_warmup_text, 1)
extract_entities(_warmup_text, ["location"], ENTITY_DEFAULT_THRESHOLD, 1)

def run_tunnels(origin, server_thread):
    cloudflared = "/usr/local/bin/cloudflared"
    if not os.path.exists(cloudflared):
        subprocess.check_call(["wget", "-q", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-O", cloudflared])
        os.chmod(cloudflared, 0o755)
    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

    def drain(stream, lines):
        try:
            for line in stream:
                lines.put(line)
        finally:
            lines.put(None)

    while server_thread.is_alive() and not DASH_STOP.is_set():
        proc = subprocess.Popen([cloudflared, "tunnel", "--no-autoupdate", "--url", origin],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            lines = queue.Queue()
            threading.Thread(target=drain, args=(proc.stdout, lines), daemon=True).start()
            last_beat = time.monotonic()
            tunnel_url = None
            while server_thread.is_alive() and not DASH_STOP.is_set():
                try:
                    line = lines.get(timeout=5)
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if line and tunnel_url is None:
                    match = url_pattern.search(line)
                    if match:
                        tunnel_url = match.group(0)
                        threading.Thread(target=announce_worker, args=(tunnel_url,), daemon=True).start()
                        print(f"LIVE_MODEL_URL={tunnel_url}", flush=True)
                if time.monotonic() - last_beat >= 60:
                    print(f"[Live worker] {tunnel_url or 'connecting'}", flush=True)
                    last_beat = time.monotonic()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
        if DASH_STOP.wait(3):
            return
    if not DASH_STOP.is_set():
        raise RuntimeError("Live worker HTTP server stopped")


def serve_live_worker():
    # Hold the port from allocation through startup so a previous kernel or
    # another notebook cannot answer this run's readiness check.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            for _ in range(60):
                if server.started:
                    break
                if not thread.is_alive():
                    raise RuntimeError("Live worker HTTP server failed to start")
                time.sleep(0.25)
            else:
                raise RuntimeError("Timed out starting live worker HTTP server")
            run_tunnels(origin, thread)
        finally:
            server.should_exit = True
            thread.join()


try:
    serve_live_worker()
except KeyboardInterrupt:
    print("Live worker stopped.", flush=True)
