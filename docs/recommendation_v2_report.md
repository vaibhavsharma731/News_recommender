# Recommendation Engine V2

**Keep V1 as the production default.** L4 with balanced 256-token inputs materially reduced cached reranking time on this CPU. The local live BM25 experiment increased p95 and returned the same number of recommendations. The experiments do not establish an editorial relevance improvement.

## Architecture and configuration

| Path | V1 | Experimental V2 |
|---|---|---|
| Cached | Clean → BGE-small embeddings → once-per-job BM25F and dense top 50 → RRF/quota shortlist of 20 → BGE-base cross-encoder, 512 tokens → boosts, MMR, calibration and saved top 10 | Same embedding and scoring infrastructure. Up to 40 unique candidates, 256-token pairs, local pinned L4 available. Hybrid reverse discovery, batch cache reads and ordered content revision checks. Small reverse pools reuse scores with the full forward ranking logic. |
| Live article | Saved vectors + bounded PostgreSQL lexical/dense/identifier/link branches → eligibility → boosts/MMR/calibration | Selectable per request. Same model-free path, experimental ef_search 120 and conservative duplicate suppression. Optional candidate BM25 reorders GIN hits before RRF. Unprepared schemas use native cover-density ranking. |

Both profiles stream embeddings to PostgreSQL per chunk, query vector presence without transferring existing vectors for upload validation, bulk insert replacement recommendations, and bypass corpus indexing on an unchanged upload with current results. BM25F sparse lookup uses existing per-term dictionaries. V2 pair preparation batch-checks text lengths. The cache key comprises ordered source/candidate IDs, the pipeline fingerprint (including model revision and preprocessing), and a digest of the ordered reranker inputs. Failed V2 scoring aborts the data transaction. Live evidence exposes algorithm, fusion score, native lexical score and separate raw BM25 when available. The monitoring buffer carries stage timings, cache hits, counts and error types; ingestion history records forward pairs, rate and reverse-cache counts.

## Small local benchmarks

Windows CPU, local PostgreSQL 18.6/pgvector 0.8.7, no remote worker. Database writes used newly created disposable databases. V1 and V2 used identical input within each comparison. Cold starts include model loading; concurrent local checks and small samples limit timing precision.

| Cached measurement | V1 BGE-base | V2 L4 |
|---|---:|---:|
| Ingest 6 CSV articles, wall seconds | 45.09 | 26.55 |
| Cold embedding articles/s, including initialization | 3.40 | 1.20 |
| Cold forward ranking pairs/s, including ranking and persistence | 1.61 | 19.32 |
| Peak RAM reported by ingestion monitor, MB | 2,419 | 733 |
| Append one article, wall seconds | 10.22 | 1.00 |
| Reverse update, seconds | 5.08 | 0.41 |
| Reverse directed scores reused / newly scored | 30 / 6 | 30 / 6 |
| Full warm rebuild of 7 rows / 42 pairs, wall seconds | 35.80 | 2.26 |
| Incremental pair ranks equal to own exhaustive rebuild | 37/42 | 42/42 |

Ingestion used the first seven records of local `articles_batch_03.csv`, six initially and one appended. The table compares complete profiles; it cannot attribute the gain to one parameter. The embedding model was identical. At 64 real articles and three anchors, recall of the exhaustive **L4 top ten** was .90 for a 20-candidate equal-weight shortlist and 1.00 at 40. A 1.25 dense vote at 40 also scored 1.00. This measures shortlist coverage of the model's ordering. The 320-row sample had no in-sample editorial links for a graded comparison.

On a separate warm CPU forward pass with L4, four threads and balanced inputs, PyTorch FP32 / AVX2 ONNX INT8 took 0.762 / 0.710 seconds for 20 pairs and 1.796 / 1.427 seconds for 40. Both shared ten of ten top positions as a set. Mean absolute logit differences were .194 and .154. ONNX Runtime and the INT8 artifact were used only for this experiment. GPU FP16 was blocked by lack of a CUDA device. L2 was intentionally skipped after the L4 speed result.

| Live measurement | V1 | V2 with BM25 |
|---|---:|---:|
| Warm p50 / p95, ms | 34.05 / 40.05 | 35.18 / 63.14 |
| SQL executions per ranking call, mean | 9.00 | 10.13 |
| Related items returned / requested | 17 / 80 | 17 / 80 |
| Repeated nonempty URL within final lists | 0 | 0 |

Live timing used 16 anchors in a 320-row copy of real stored articles and vectors. Each ranking ran twice; the second call was timed. Timing and SQL counts start with the source object loaded and exclude HTTP, registry lookup and response caching. GIN/native nomination at 50 recovered .644 of full BM25 top ten on average for 16 bounded OR queries. A separate live run weighting dense votes at 1.25 changed zero of 16 final lists. Keep equal weights. Vector norms ranged from .99999994 to 1.00000011. HNSW recall@10 against exact cosine was 1.00 at ef_search 200, 80 and 120 over 12 anchors, with sequential scans disabled for this index-specific test. The ordinary lexical plan on this small table chose sequential scans, taking 2.733 ms on the inspected query. Large-RDS plan choice, index build cost and p95 remain unverified.

No graded newsroom judgments were available in the sample. See [the manual review export and schema report](event_ranking_readiness.md). Of particular interest are broad matches between articles about the same family with different subjects.

## Trying the experiment and rolling back

- Keep `NEWSREC_ENGINE_PROFILE=v1` for existing installations. For cached experiments, start a **separate local process and dataset** with `NEWSREC_ENGINE_PROFILE=v2` and `NEWSREC_RERANKER=cross-encoder/ms-marco-MiniLM-L4-v2`. Clear a previous model's revision override so the L4 pin is selected. Leave the embedding configuration unchanged. L4 runs locally because the current remote protocol cannot verify the reranker revision. The existing BGE worker path is available with its original model.
- Compare saved results using parallel cached datasets built under the two profiles and the existing comparison screen. Select Live V1 or Live V2 on the same live dataset for a fresh comparison. The live API accepts `algorithm` on existing-article requests.
- Cached schema initialization adds a nullable `pair_revision` to the existing candidate cache. To build BM25 statistics for an isolated **test** live schema, opt into `NEWSREC_LIVE_BM25=1` before schema creation/migration. Migration takes a write lock while initializing statistics; the existing compact GIN index nominates candidates. After installation the triggers maintain statistics regardless of the selected reader. No extra GIN or HNSW rebuild is required. Unset the build flag to avoid preparing other schemas.
- Roll back serving by selecting V1 and the original V1 dataset and restoring its process environment, including reranker/revision. Existing published rows and embeddings remain readable. Switching a process profile does not reconstruct older rankings overwritten by ingesting into the same dataset; use separate datasets for comparison. The additive tables/columns can stay. No production deployment, schema change or dataset write was performed.

## Changed files and validation

Configuration and scoring: `config.py`, `src/retrieval.py`, `src/reranker.py`, `src/model_registry.py`, `src/duplicates.py`, `src/evidence.py`. Storage and ingestion: `db/connection.py`, `db/repository.py`, `db/live_bm25.py`, `db/pipeline.py`. Serving/monitoring: `api/server.py`, `api/monitoring_routes.py`, `api/production_server.py` (isolates the protected middleware stack from the development app). Comparison: `frontend/index.html`, `frontend/js/api.js`, `frontend/js/compare.js`. Tests: `tests/test_engine_v2.py`, `tests/test_live_preprocessing.py`. Documentation: this report, the readiness report and the [implementation checklist](v2_progress.md).

Existing runtime dependencies suffice. Experimental CPU INT8 measurements used a temporary ONNX Runtime installation. Reference material: [Sentence Transformers inference backends](https://www.sbert.net/docs/cross_encoder/usage/efficiency.html), [ONNX quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), [PostgreSQL full-text ranking](https://www.postgresql.org/docs/current/textsearch-controls.html), [pgvector exact, HNSW and iterative scans](https://github.com/pgvector/pgvector).

The final V1 and V2 full regression runs each passed 165 tests with three fixture-dependent skips on disposable local PostgreSQL. A separate populated fixture passed the two industrial checks, and a separate two-database run passed all four physical split-storage tests. Focused V2 checks passed 52 model and pipeline migration tests. Browser comparison, large RDS plans, GPU/remote-worker behavior and graded relevance remain unverified.
