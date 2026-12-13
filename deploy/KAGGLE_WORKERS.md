# Kaggle workers

The registered pipelines use separate workers. Precompute can fall back from
`PRECOMPUTE_MODEL_URL` to `REMOTE_MODEL_URL`. Live uses `LIVE_MODEL_URL` or its CPU configuration.

## Live V2-C

Import [kaggle_live_v2c.ipynb](kaggle_live_v2c.ipynb) into a private Kaggle GPU session with Internet and the `WORKER_TOKEN` secret enabled. Set the matching `REMOTE_MODEL_TOKEN` and the printed `NEWSREC_V2C_WORKER_URL` locally. This separate URL preserves the existing Live connection. The dashboard can also use the shared Live URL if it points to a V2-C worker. Check the [build steps and exposure limits](../docs/LIVE_V2C.md) before uploading.

Regenerate with `python deploy/build_kaggle_v2c.py` after editing the shared Python source. The generator checks its replacement points and compiles the new cell. The notebook requires authentication for inference, reports `v2c_version=1` and echoes ordered article IDs. Keep the original workers available.

## Precompute worker

`kaggle_v2_worker.ipynb` is the **precompute** worker. It serves embedding and
cross-encoder reranking and should be connected in Admin as
**Precompute worker**. Its contract is unchanged by Live entity work. On a T4x2
runtime it runs an independent embedder+reranker replica per GPU with separate
execution queues, accepts rerank requests up to 1024 pairs with a separate GPU
microbatch, and exposes per-GPU utilization/VRAM/timing on the authenticated
`/stats` endpoint. FP16 is kept only when its consistency check passes, OOM
halves the microbatch automatically, and a single-GPU or CPU runtime falls back
to one replica. See `docs/PRECOMPUTE_PERFORMANCE.md` for the measured results.

## Live worker (`kaggle_live_worker.py` / `.ipynb`)

The live worker serves BGE embeddings and GLiNER entity extraction. Live
ranking itself stays in PostgreSQL (GIN/BM25 + bounded vector retrieval), so
the worker never ranks and never loads the experimental XGBoost artifact.

### T4x2 setup

1. New Kaggle notebook, **Accelerator: GPU T4 x2**, Internet **on**.
2. Add a secret `WORKER_TOKEN` (Kaggle → Add-ons → Secrets) and paste the same
   value into the backend environment as `REMOTE_MODEL_TOKEN`. Requests without
   the `X-Worker-Token` header are rejected with 401; `/health` stays open for
   liveness.
3. Copy the cells from `deploy/kaggle_live_worker.ipynb` (it mirrors the `.py`)
   and run all. The last cell starts the tunnel and prints the public URL.
4. In Admin, connect that URL as **Live worker**.

Device layout is automatic:

| Runtime | BGE | GLiNER |
| --- | --- | --- |
| T4 x2 | `cuda:0` | `cuda:1` |
| T4 x1 | `cuda:0` | `cuda:0` (serialised, shared lock) |
| CPU | `cpu` | `cpu` (serialised) |

With two GPUs the `/process` endpoint runs embedding and extraction
concurrently on separate devices; with one GPU they are serialised by a lock.
Mixed precision is opt-in (`WORKER_FP16=1`) and only enabled after an
embedding-consistency check passes. OOM errors automatically halve the batch
and retry.

### Endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | open | liveness, devices, models, VRAM summary |
| `POST /embed` | token | BGE embeddings (unchanged contract) |
| `POST /extract_entities` | token | GLiNER extraction (ingestion only) |
| `POST /process` | token | combined embed + extract |
| `GET /stats` | token | request/batch counters, OOM and retry counts |
| `GET /diagnostics` | token | per-device VRAM, benchmark history |
| `POST /benchmark` | token | BGE 64/128/256 and GLiNER 16/32/64/128 sweep |
| `POST /cancel` / `/reset_cancel` | token | cooperative cancellation for a running batch |

Run the benchmark once after startup and choose the batch sizes it reports as
fastest for your text lengths; the defaults are conservative, not tuned.

### Ingestion options the worker honors

- `WORKER_EMBED_BATCH` (default 128), `WORKER_ENTITY_BATCH` (default 32)
- `WORKER_MAX_TEXTS` (default 512) request cap
- `WORKER_MAX_CONCURRENT` (default 2) bounded request concurrency
- `WORKER_FP16=1` to allow the consistency-checked fp16 path

The backend uses persistent HTTP sessions with bounded concurrency, retries
with backoff, and never logs credentials or full request bodies.

### Backend environment variables (Live vs Precompute)

- `PRECOMPUTE_MODEL_URL`: Kaggle V2 worker URL (`kaggle_v2_worker.ipynb`).
- `LIVE_MODEL_URL`: Kaggle Live worker URL (`kaggle_live_worker.ipynb`).
- `REMOTE_MODEL_TOKEN`: Shared secret matching `WORKER_TOKEN` on both workers.
- `NEWSREC_LIVE_HTTP_BATCH` (default `64`): Articles per HTTP `/process` or `/extract_entities` request (benchmark `32`, `64`, `128`, `256`).
- `NEWSREC_ENTITY_MICROBATCH` (default `32`): GLiNER GPU microbatch inside the worker.
- `NEWSREC_LIVE_ENTITY_CPU_FALLBACK` (default `0`): Keep `0` in production so worker downtime pauses/marks batches for resumption instead of moving thousands of articles onto Render CPU.
- `NEWSREC_LIVE_BM25` (default `0`): Set `1` if testing Level 2 experimental ranker (required for corpus BM25/IDF parity).

### Render CPU for live inference

On a Render instance sized to hold BGE and GLiNER in memory together, set
`NEWSREC_LIVE_BACKEND=cpu`, use `bash deploy/install-render.sh` as the build
command, and rebuild. This installs CPU PyTorch and the live model dependencies.
The live pipeline ignores saved tunnel URLs in this mode. Precompute retains
its own worker. Leave the variable unset on the local server to use its saved
Live Kaggle URL. The default free Render blueprint keeps remote inference.
