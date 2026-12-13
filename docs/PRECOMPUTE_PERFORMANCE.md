# Precompute pipeline performance

## Local transfer check, 14 December 2026

The new workers negotiate gzip for responses of 4 KiB or more. Updated Precompute workers also advertise `indexed_pairs`. For those workers repeated strings travel once with ordered pairs of indices. Older workers receive full pairs. Cancellation checks in the per-article loop are throttled to twice per second. Checks at model calls and before publication remain in place.

| Synthetic payload | Original bytes | Optimized bytes | Reduction |
| --- | ---: | ---: | ---: |
| 128 x 384 random float32 values as JSON, gzip level 1 | 1,014,255 | 487,987 | 52% |
| 1,024 text pairs, one source per 32 candidates, indexed request | 1,235,592 | 648,793 | 47% |

These are payload sizes. CPU, provider queue, region, cold starts, database distance, cache state and transaction time still affect total duration. Compare the same export on both backends with matching worker type and database, tracking cold and warm runs separately. A [laptop run](../deploy/README.md#settings-and-notebook-control) keeps processing and checkpoints on the laptop.

## Earlier benchmark

Scope: the **Precompute** pipeline only (`db/pipeline.py`, `src/model_registry.py`,
`src/reranker.py`, `src/retrieval.py`, `deploy/precomputation/kaggle_precomputation.ipynb`). The Live
pipeline, its GLiNER extraction and the Level 2 ranker were not modified.
Models, revisions, token budgets, scoring weights, candidate counts, MMR,
calibration and reverse-update semantics are unchanged.

## Phase 1 - where the time actually goes

| Stage | Finding |
| --- | --- |
| CSV parse/clean | `pandas.read_csv` + `clean_dataframe`; measured in `_stage_ms` as `parse_ms` / `clean_ms`. Not the bottleneck. |
| Embedding | Only for new/changed articles; already chunked (128 texts) and persisted per chunk. `RemoteEmbedderClient` still used one `urllib` request per chunk without a persistent session. |
| Full-corpus load + BM25 | `_load_full_corpus` loads every ORM article (including 384-d embeddings) and rebuilds `BM25Index` on every job. O(corpus) and unavoidable for correctness with the current design; it is reported honestly in `index_ms`. Not changed. |
| Dense retrieval | `np.argsort(-scores)[:n_retrieve]` sorted the whole corpus for every source article - O(n log n) per article. Now `argpartition` + k-sort (O(n)); measured **5.6x** faster on 20k rows, and the win grows with corpus size. |
| BM25 retrieval | Sparse postings accumulation; already O(postings). Unchanged. |
| Pair preparation | New split (`_prepare_article`) so a group of articles shares one rerank call. |
| Remote reranking requests | **The dominant deployed bottleneck.** One `score_pairs` call per source article = at least one HTTP request per article (128-pair chunking), each paying the full Cloudflare round trip for only ~40 pairs. |
| HTTP round-trip overhead | Minutes per thousand articles of pure latency; the worker spends most of the wall time waiting for requests, not computing. |
| Worker queue / inference | Old notebook had a single GPU lock, one model replica, `RERANK_BATCH_SIZE=128` fixed, no per-GPU stats. |
| GPU utilization | Not measurable before: no per-GPU counters existed. |
| Persistence | Per-article `save_recommendations` + `replace_candidate_cache` inside the job transaction; commits only every 5 articles. Kept (atomic publication is a requirement), but timing is now recorded. |
| Reverse pass | Also one rerank call per old article. Now batched across old articles. |
| DB statement count | Reverse cache reads were already batched (32 ids). Writes are per article by design for atomicity. |
| `render.yaml` | The control plane runs one uvicorn worker with `NEWSREC_NEURAL=0`; no neural work happens there, confirming all model time is remote/local-worker time. |

## Phase 2 - cross-article batching

`_precompute_for_article` was split into:

- `_prepare_article(idx, ...)` - BM25 candidates, dense candidates, quota fusion,
  duplicate removal (steps A-C).
- `_finalize_article(prepared, rerank_scores, ...)` - blend, boosts, MMR,
  calibration, evidence, cache rows (steps D-H).

The forward loop prepares up to `PRECOMPUTE_GROUP_ARTICLES` (16) articles,
collects all their uncached pairs, and calls
`Reranker.score_pair_batch(pairs, batch_size=microbatch)` in chunks of
`PRECOMPUTE_HTTP_PAIRS` (default 1024). The reverse pass does the same for a
group of old source articles before finalizing and persisting each one.
`score_pair_batch` builds each pair with the same `build_reranker_pairs`
budgeting as `score_pairs`, so pair text and probabilities are identical.

- HTTP request size and GPU microbatch are separate settings:
  `PRECOMPUTE_HTTP_PAIRS` and `PRECOMPUTE_GPU_MICROBATCH` (sent to the worker as
  `microbatch`; older workers ignore the field).
- Pair order is preserved; scores are mapped back by (article, slot), so
  directional pair semantics and the score-to-article mapping are exact.
- Cached pairs are never reranked: the forward path has no cache input; the
  reverse path reuses version-compatible cached scores and only sends the
  missing ones.

## Phase 3 - both Kaggle GPUs (`deploy/precomputation/kaggle_precomputation.ipynb`)

The notebook is regenerated and directly runnable with Run All:

- Explicit device detection: every `cuda:i` gets its own `DeviceWorker` with
  independent embedder and reranker replicas, its own lock and queue.
- Embedding requests are split into contiguous per-device chunks and run
  concurrently; results are reassembled in the original order.
- Rerank pairs are split into microbatches, distributed round-robin across
  devices, and reassembled in order.
- No global GPU lock: devices run in parallel, same-device work serializes.
- FP16 is attempted per device and kept only if a consistency check passes
  (rerank max |diff| <= 2e-3, embed min cosine >= 0.999); otherwise FP32.
- OOM recovery halves the microbatch (down to 1) with `empty_cache()`.
- `/stats` (token-protected) returns per-GPU utilization avg/max, VRAM/peak,
  embed/rerank inference time, queue wait max, OOM count; `/health` keeps the
  `reranker_model`/`reranker_revision` fields the backend verifies.
- Single-GPU and CPU fall back to one worker; the Cloudflare tunnel loop and
  `X-Worker-Token` authentication are unchanged.

## Phase 4 - CPU and database

- `_topk_positions` uses `argpartition` for BM25 and dense top-K selection
  (falls back to argsort when k is close to n). Measured 5.6x at 20k rows.
- BM25 is sparse and was left alone; tokenization is cached in the index.
- DB writes stay per article inside the job transaction to preserve atomic
  publication; reverse cache reads stay batched. Cancellation is now also
  checked before the reverse-pass commit, so a cancel requested during the
  final group still rolls back instead of publishing.

## Phase 5 - optional full CSV jobs on Kaggle

[Full CSV execution](../deploy/README.md#full-csv-jobs-on-kaggle) is opt-in. It runs the existing pipeline in a private notebook with loopback inference and direct writes to the selected PostgreSQL database. The API still validates the upload, stages it in PostgreSQL and monitors the run. This avoids remote inference transfers per batch but adds queue, install, model load, CSV transfer and potentially remote database costs.

The transfer and local benchmarks in this document do not measure a full Kaggle run. To compare, use identical input, database snapshots, pipeline settings and batch size. Measure from the upload click through publication of the last article and separately through confirmed GPU release. Record cold and warm trials separately. Compare article throughput, counts, output quality, database load and accelerator time. A warm local worker may finish a small file sooner.

## Phase 6 - monitoring

Recorded per job in `execution_records.stage_timings`:

- `forward_pairs`, `forward_http_requests`, `forward_avg_pairs_per_request`,
  `forward_pairs_per_second`, `rerank_ms_per_article`
- `reverse_http_requests`, `reverse_http_pairs`, `reverse_avg_pairs_per_request`,
  `reverse_reused_pairs`, `reverse_scored_pairs`, `reverse_articles`
- `rerank_http_requests`, `rerank_http_pairs`, `rerank_avg_pairs_per_request`,
  `rerank_http_roundtrip_ms`, `rerank_worker_inference_ms`,
  `rerank_network_overhead_ms`
- `job_http_requests`, `job_http_pairs`, `job_http_roundtrip_ms`,
  `job_worker_inference_ms`, `job_network_overhead_ms`
- `gpu0_util_avg_pct`, `gpu0_util_max_pct`, `gpu0_vram_peak_mb` (and `gpu1_*`),
  `worker_fp16`, `worker_oom_events`, `worker_queue_max_ms`

Concurrent work (forward and reverse stages, the two GPUs) is reported
independently and never summed. Missing values are `None`, never a fake zero.

## Measured results (actual, this machine)

`python scripts/benchmark_precompute.py --corpus 20000 --articles 500`
(Windows, CPU-only; network/inference for the rerank part are simulated
constants printed in the output - only the batching structure and CPU work are
measured):

```
workload: 20000 corpus rows, 500 sources, 20000 pairs
CPU (real): BM25 build 1005 ms | prepare 23254 ms (46.51 ms/article)
top-K (real): argsort 0.99 ms vs argpartition 0.18 ms -> 5.64x
requests (simulated net): baseline 500 -> batched 20 (25.0x fewer)
rerank wall (simulated): 91675 ms -> 19041 ms (4.81x)
```

Interpretation: with ~40 pairs per article, batching turns one request per
article into one request per ~25 articles. The real remote speedup is bounded
by the worker's actual inference time and must be measured on Kaggle with the
notebook's own timings (`/stats`, `server_ms`) - no remote numbers are claimed
here.

Correctness: `tests/test_precompute_batching.py` runs the batched group route
against the per-article reference route on the same data (exact rank, raw rank,
calibrated score, rerank score and boosted score match for every article) and
verifies reverse pairs from two source articles are scored in one call.
`tests/test_cached_precompute.py` and
`tests/test_cached_cancel_integration.py` pass unchanged in behaviour.

## Unresolved bottlenecks / limitations

- Full-corpus ORM load + BM25 rebuild per job is O(corpus); caching it safely
  across jobs needs a corpus-version protocol that was out of scope.
- Per-article DB writes limit write throughput but preserve atomic publication;
  bounded bulk writes would need a redesign of the rollback path.
- `_prepare_article` costs ~46 ms/article at 20k rows on this CPU machine,
  dominated by BM25 query normalization and candidate fusion; it now runs once
  per article instead of being interleaved with network waits.
- Real dual-GPU speedup could not be measured here (no CUDA). The notebook
  exposes the measurements (`/stats`, per-GPU inference time, benchmark via
  `/rerank` with `microbatch`) so the T4x2 numbers can be produced on Kaggle.
- The FP16 consistency threshold is conservative; if a device rejects FP16 the
  worker silently stays FP32.
