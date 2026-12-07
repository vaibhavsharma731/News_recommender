# V2 implementation checklist

## Recommendation engine specification

Scope: local experimental implementation. [Benchmarks, configurations and rollback](recommendation_v2_report.md) · [Schemas, scoring and manual review](event_ranking_readiness.md). Tested means verified at the stated scale.

| ID | Requirement | Status | Evidence or limit |
|---|---|---|---|
| A1 | Embedding reuse and batching | tested | Same pinned BGE, bounded chunk writes, zero embeddings on seven-row rebuild. No embedding throughput gain established. |
| A2 | BM25F correctness and reuse | tested | Existing per-field statistics and tokenization; sparse scoring uses indexed positions. Idempotent fast path precedes index construction. |
| A3 | Union, deduplication, 40 candidates | tested | Three anchors, 63 available candidates each; model-reference recall@10 .90 at 20 and 1.00 at 40. |
| A4 | Compare weighted fusion | tested | Dense weight 1.25 tied equal weights at 40. Equal weights retained. |
| A5 | Alternative cross-encoder | tested | Pinned L4 CPU versus BGE; L2 intentionally skipped after adequate L4 acceleration. |
| A6 | Balanced 256-token input | tested | L4 ingestion and 20/40-pair inference with the lead representation. Embedding recipe preserved. |
| A7 | Runtime and batching | tested | PyTorch FP32 and AVX2 ONNX INT8 measured. Existing lazy loading/worker contract reused. GPU FP16 and GPU batch sizing blocked (no CUDA). |
| A8 | Directional revision-aware cache | tested | Reverse reused 30 ordered scores and evaluated six; old or invalid entries are rescored. |
| A9 | Bounded reverse refresh | tested | Hybrid discovery, paged cache reads, selective CE. All 42 V2 ranks matched the seven-row rebuild. Broad-corpus exhaustive parity unverified. |
| A10 | Conservative duplicate suppression | tested | Tracking-URL duplicates suppressed, distinct follow-up URL retained in test. Same headline alone cannot drop a story. |
| A11 | Vectorized MMR and shared controls | tested | Existing matrix MMR and calibrated blend retained; regression tests and local ranking paths exercised. |
| A12 | Bulk transactional persistence | tested | Isolated jobs, incremental/full rebuilds and cancel integration. Replacement and revision metadata share the job transaction. |
| B1 | GIN, tsvector and PostgreSQL plans | tested | EXPLAIN ANALYZE on 320 rows favored sequential lexical scans. Large-server plans unverified. |
| B2 | Weighted representation | tested | Weighted headline/summary/existing terms/body BM25 input; one compact GIN candidate index. |
| B3 | Distinctive bounded queries | tested | Reused focused headline phrases, context and exact identifiers with SQL binds. |
| B4 | Genuine bounded BM25 and native fallback | tested | Insert/update/delete/truncate and hand calculation; sample nomination recall .644. RDS execution blocked by no-production-write constraint. |
| B5 | Live RRF weights | tested | Equal and dense ×1.25 changed zero final lists on 16 anchors. |
| B6 | HNSW normalization, recall, filtering | tested | Exact reference, 12 anchors, ef 80/120/200. Larger filtered pools and RDS tail latency unverified. |
| B7 | SQL efficiency | tested | Batched hydration; registry metadata reused; measured repository/ranking SQL counts in report. BM25 costs extra queries. |
| B8 | Eligibility, boosts, calibration | tested | Existing thresholds retained, raw BM25 separate from cover-density score; no graded validation of calibration. |
| B9 | Bounded duplicates and diversity | tested | Shared copy filter plus existing MMR. Zero repeated URLs in either sample. |
| B10 | Model-free existing-article retrieval | tested | Live ranking used saved normalized vectors with models off. |
| C1 | Version selection and schema isolation | tested | Distinct cached fingerprints; live request validation and cache key include profile. Local isolated cached/live datasets exercised. |
| C2 | Existing comparison and evidence | implemented | Live profile options and evidence payloads implemented; JS syntax checked. Browser interaction remains unverified. |
| C3 | Monitoring and failure handling | implemented | Real stage/count/rate and error fields; cache and transaction tests. GPU OOM injection and managed worker outage not exercised. |
| C4 | Comparable measurements and relevance review | tested | Cached/live/CPU benchmarks and manual review export. Editorial quality remains unverified. |
| D | Event readiness report | implemented | Shared article DDL, identifier matching, scoring, timings, constraints and four actual results documented. |
| E | Final report and rollback | implemented | Architectures, changed files, dependencies, measured outcomes, gates and rollback documented. |
| Scope | Event ranking, NLP, teacher/student models, new evaluation tabs, production deployment | intentionally skipped | Explicit exclusions in the attached specification. |

## Earlier storage and UI release

Release checked: `a363ca2` on Render. **Tested** applies only to the evidence stated. **Implemented** means the code exists but the requested behavior still needs verification. Pending and blocked rows are open.

| Requirement | Status | Evidence or remaining check |
| --- | --- | --- |
| Filter live anchor articles by a single year; simplify the sidebar | implemented | Year picker and year filter shipped in `a8995ce`. Verify anchor year and sidebar interaction in a browser. |
| Run related articles only on explicit click | implemented | The live picker selects an anchor and the Run button requests results. Browser request-count check pending. |
| Expand milliseconds into individual stage timings | implemented | Live timing details render the API stage durations. Verify an expanded report for a real recommendation. |
| Use settings without typing for routine actions | implemented | Cloud/local selection, saved worker reconnect and schema verification have buttons. First-time custom URLs and admin authentication require input. |
| Improve header and admin layout; identify both database providers | tested | Previous production browser check showed separate RDS and Supabase online indicators and dataset tables without page errors. Local and Kaggle indicators exist; their online transitions still need a device check. |
| Keep cloud precompute on Supabase, including during an RDS outage | tested | Two-store test verified independent registration, cached reads and upload-worker binding with primary checkout forced to fail. Render health reported an empty Supabase dataset and 50,000 live articles on RDS. |
| Remove old RDS precompute data; start fresh | tested | Production deleted the 531-article cached dataset. The subsequent registry listed only Supabase Precompute and Render Demo 50k. |
| Migrate the old precomputed articles | intentionally skipped | User explicitly chose deletion and a fresh dataset. |
| Create and delete datasets from the protected admin panel on either store | tested | Prior production API create/delete and admin UI check with fixture data; disposable two-store test created and deleted on both. End-to-end clicking Delete on production live data was intentionally avoided. |
| Start/stop RDS and use local live storage when stopped | implemented | Stop handler attempts local selection if the saved backend uses the same Supabase project. Actual AWS stop/start and laptop handoff unverified. |
| Global online/offline selection for both pipelines | implemented | Admin selects Render or the saved laptop backend. Both-local operation depends on laptop database configuration and has not been verified end to end. |
| Independent Supabase on/off button | pending | Admin shows status and schema verification. There is no independent power control. |
| Monitor storage and fit about 4,000 precomputed articles in the free allowance | implemented | Storage endpoint and usage meter exist. Capacity remains unverified without representative article, vector and recommendation sizes. |
| Report AWS credits remaining and RDS usage | implemented | Panel has separate balance and usage fields, including an unavailable state. Production billing amounts have not been verified. |
| Connect Kaggle/Colab GPU and show its status | implemented | Admin accepts a worker URL and displays the reported device. A live GPU-backed recommendation has not been verified. |
| Confirm connected account identities and AWS IAM inventory | pending | Project and database endpoints were verified previously. Account ownership, AWS root email and IAM roles were not established by those checks. |
| Deploy updates and verify the running version | tested | Render reported `a363ca2` live. Production health confirmed both provider hosts and article counts. |
| Verify pipeline behavior and performance across the regression suite | tested | V1 compatibility suite passed 165 tests on disposable PostgreSQL. See current V2 gate results above and verification below. |

## Verification

- Targeted: all four tests in `tests/test_split_storage.py` passed with two disposable local PostgreSQL/pgvector databases. The first attempt hit a Windows temp-directory permission error; retry used a fresh pytest base directory.
- Regression: `python -m pytest -q --tb=short --disable-warnings` finished with **145 passed, 9 failed, 6 errors, 6 skipped** on disposable local PostgreSQL in single-store light mode with model downloads disabled. The dedicated run above covers split mode.
- Open failures: model activation and ingestion tests received unexpected response codes or lacked the expected `state` field; a text-query test received 409; a live ranking test received 404. These are observed symptoms. The suite did not establish their causes or validate all pipeline behavior.

## V2 verification update

- The preceding 145/9/6 result describes the earlier storage release. After the V2 changes, a complete disposable-database run passed **165 tests with 3 fixture-dependent skips**. The two skipped industrial checks passed on a separate populated local fixture, and four split-storage checks passed against two disposable databases.
- The dedicated V2 profile run passed **165 tests with 3 fixture-dependent skips** on disposable PostgreSQL. A populated local fixture separately passed the two industrial checks; the split-storage suite passed against two disposable databases. JavaScript syntax and Python compilation checks passed.
- CPU and local PostgreSQL benchmarks cover small samples. Graded editorial quality, remote GPU operation, browser comparison interaction and large RDS plans remain unverified.
