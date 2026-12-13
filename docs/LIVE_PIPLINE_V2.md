# live_pipline_v2 design and rollout

The [Live V2-C dashboard and build-c runbook](LIVE_V2C.md) use mode C. The generic commands below start in A on an empty database and read the current assignments after a refresh. Both paths use the same V2 schema. Run `init` once before writing to a legacy V2 schema. See [model trials](LIVE_V2_TRIALS.md) and [event and narrative clustering](LIVE_V2_CLUSTERING.md) for the earlier comparisons. Measurements below this runbook describe the first implementation.

## Plan recorded before implementation, 13 December 2026

The task is article-to-article recommendation for English Indian Express stories. A lakh means 100,000 articles. The first scale test will use that many rows. All figures in this section are engineering targets.

1. Keep Live and Precompute intact. Use a dedicated V2 PostgreSQL schema, a command-line importer and an opt-in read API. Reuse the Kaggle Live inference contract and allow a copy of already embedded articles to avoid paying twice. Stream bounded batches, make retries idempotent and support corrections and withdrawals.
2. At ingestion store a 384-dimensional vector, selected typed entities, headline and summary terms, editorial links, publication time and structured event clues. Group articles by explicit event keys such as exam and year. Permit multiple keys per article. Avoid pairwise corpus clustering and transitive merges on a shared politician. No final recommendations are written.
3. At request time retrieve approximate semantic neighbors and indexed candidates from event, entity and lexical postings plus editorial links. Recompute cosine similarity only on a small pool. Score evidence, check contradictory event details and duplicates, then select complementary stories. Return reasons, coverage and timings. Prefer a short list over unrelated filler.
4. Measure p50, p95, p99, throughput, errors, database size, query plans and approximate-search recall. Initial targets are warm single-client p95 under 50 ms and four-client p95 under 100 ms for top five on a local network, without result caching. Measure cloud networking and cold starts separately. Test relevance on the project's partial judgments and hard negatives. Require an independently reviewed time- and story-separated set before asserting improvement. Compare with Live at matched coverage, including no-result rate, wrong-event rate, direct recall and NDCG@5.
5. Keep activation separate from build, validate restore and fail closed on incomplete initial indexes. Release only after checking freshness under concurrent writes, database capacity, editorial review and rollback.

## Research informing the plan

- [News stream clustering at EACL](https://aclanthology.org/2021.eacl-main.198/) combines sparse, dense and entity evidence. [Time-aware document embeddings](https://aclanthology.org/2024.lrec-main.1416/) motivate different time scales by event. Start with explainable keys and time decay. Evaluate learned clustering against repeat elections, exams and cases.
- [PostgreSQL ordered indexes](https://www.postgresql.org/docs/current/indexes-ordering.html) allow early stopping. [pgvector](https://github.com/pgvector/pgvector) describes HNSW, its recall tradeoffs and half-precision options. [AWS operations guidance](https://aws.amazon.com/blogs/database/running-pgvector-in-production-on-amazon-aurora-postgresql/) highlights memory and filtered recall. Start with one full-precision index. Quantize only after measuring recall and storage pressure.
- [Hybrid retrieval experiments](https://arxiv.org/abs/2210.11934) found rank fusion sensitive to parameters. Use interpretable evidence scores with conservative initial weights and compare alternatives on local judgments.
- [GLiNER 2.5](https://huggingface.co/fastino/gliner2.5-base-v1) supports structured extraction. Test its accuracy and GPU seconds per thousand stories against the pinned worker before replacing it. [LambdaMART](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) needs groups of judged candidates per source. The existing five-class model has proxy features and AI draft labels. Neither model change is justified by an independent newsroom evaluation yet.

## What runs

V2 is a separate article-to-article service. It assumes one English publisher corpus on the primary PostgreSQL database. The exact spelling is `live_pipline_v2`. Existing Reader, Precompute and registered Live paths retain their own behavior.

| Stage | Work | Cost control |
| --- | --- | --- |
| CSV preparation | Clean the publisher export, budget the text, compare input hashes, run BGE-small-en-v1.5 and GLiNER on the Live worker | Fixed batches. Unchanged items skip article inference. Worker verification sends a small probe. |
| Publication | Save 384-dimensional vectors, title, URL, section, UTC publication time, up to eight names, structured facts and editorial links | Reuse the current PostgreSQL service. Replace a changed article and its postings in one transaction. |
| Candidate search | Retrieve up to 41 HNSW neighbors including the source, up to 14 posting keys with five earlier and four later hits per key, plus up to eight outgoing editorial links | At most 175 raw hits by default, 184 with optional B/C and 193 with optional D before deduplication. A single statement reads a consistent snapshot. PostgreSQL calculates exact cosine within the pool. |
| Selection | Check event conflicts, repeated bulletins, duplicate headlines and stale evidence. Combine cosine, normalized headline and summary overlap, shared names, event keys, editorial links and time separation. Deduplicate the returned headlines. | Only the candidate pool is scored. No query embedding, full article transfer, GPU, XGBoost, reranker service or final-result cache. |

Optional after a batch, `python -m live_pipline_v2 cluster --mode c` adds offline event groups. Use `--mode d` for two levels, `--mode b` for the semantic control or `--mode off` to remove these extra postings. Run `status` to inspect `cluster_postings`. No automatic background refresh is scheduled. See the [clustering runbook](LIVE_V2_CLUSTERING.md) before enabling a mode.

Default event groups use exact, overlapping keys such as an exam and year or a named entity and fiscal quarter. Articles without these clues can still match. The ordered posting lists use title terms, phrases, typed names and event keys. They do not calculate BM25. The coefficients in `ranking.py` are initial heuristics. Scores can exceed one. Treat them as ordering signals. The request returns reasons, rejected counts and internal timings. A short list or empty list is valid.

## Local build and serving

Use the project virtual environment, PostgreSQL with pgvector and the primary connection specified by `DATABASE_URL` or the existing `POSTGRES_*` settings. Check the database target before running writes. Use a separate database for a different corpus or a changed model recipe. V2 never selects the cached store. The CLI uses a PostgreSQL session advisory lock to exclude competing V2 writer commands. Use a direct connection or session pooling for writers.

1. Prepare a working database and install the vector extension with the database owner if necessary. Run the initial command once.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 init
~~~

2. Choose one ingestion path. For new exports use the existing Live worker for [Kaggle](../deploy/live_pipeline/kaggle_live_worker.ipynb) or [Colab](../deploy/live_pipeline/colab_live_worker.ipynb) in [worker mode](../deploy/README.md#run-a-notebook) with matching `WORKER_TOKEN` and `REMOTE_MODEL_TOKEN`, a configured `LIVE_MODEL_URL` and the pinned revisions from `config.py`. Use an approved worker for the content. The worker receives article text. V2 checks its role, model names, revisions and dimension. Supply a stable article ID, title and timezone-stamped publication date, ideally with description, body, URL, section and linked IDs. The shared CSV parser interprets naive dates as UTC. Use one authoritative row per ID to avoid ambiguity across batches.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 ingest "path\articles.csv" --batch-size 128
~~~

   To reuse an existing registered Live dataset in the same database, supply its dataset ID and the verified BGE revision used to generate it. Legacy rows do not carry enough provenance to determine that revision automatically. The command below shows the default pinned revision. Only use it when it matches the source. The importer copies vectors, accepts only current successful typed extractions and reports rows skipped for missing dates or embeddings. Stop source edits during this copy or replay deltas afterward.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 import-live DATASET_ID --source-revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
~~~

3. Reconcile imported and skipped counts. Activate after the whole initial corpus is present. Activation creates the HNSW index and runs ANALYZE. Check readiness, dates, coverage and disk use.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 activate
.\venv\Scripts\python.exe -m live_pipline_v2 status
.\venv\Scripts\python.exe -m live_pipline_v2 recommend ARTICLE_ID --top-k 5
~~~

4. Start the independent read API or set the same flag before starting the existing FastAPI application. The default is off. For production give the serving account read access only to the V2 schema and required extension objects. The API has no write routes.

~~~powershell
$env:NEWSREC_LIVE_V2_ENABLED = "1"
.\venv\Scripts\python.exe -m uvicorn live_pipline_v2.routes:app --host 127.0.0.1 --port 8012
~~~

   Send GET `/api/live_pipline_v2/recommend?article_id=ARTICLE_ID&top_k=5`. Valid sizes are 1 to 20. Unknown or scheduled sources give 404. Invalid parameters give 422. An unavailable database, inactive index, busy worker pool or expired lookup gives 503. V2 uses a 350 ms PostgreSQL statement timeout and a 450 ms HTTP lookup budget including checkout. Each server process permits eight concurrent V2 lookups. A timed-out worker retains its slot until it exits. Response encoding, network and gateway delays can exceed the remaining 50 ms. Set request deadlines and rate limits at the gateway. Publish only articles the requesting audience may see. This endpoint does not enforce subscription or per-user policies.

5. Feed additions and corrections with the same commands. Each batch commits independently. Resume by retrying after a failure. After activation PostgreSQL maintains both indexes on writes. The import paths upsert and retain absent IDs. Feed withdrawals explicitly and exclude withdrawn articles from future inputs to avoid republishing them.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 withdraw ARTICLE_ID
~~~

## Validation and operations

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 benchmark --requests 500 --clients 1 --exact-checks 50
.\venv\Scripts\python.exe -m live_pipline_v2 benchmark --requests 500 --clients 4 --exact-checks 0
.\venv\Scripts\python.exe -m live_pipline_v2 evaluate research/event_entity/pair_reference.csv
.\venv\Scripts\python.exe -m research.event_entity.evaluate_v2_archive "newsrec_live_codex_research_bundle (1).zip"
.\venv\Scripts\python.exe -m pytest -q tests/test_live_pipline_v2.py
~~~

Use a staging copy. Benchmark sampling and exact recall checks deliberately scan the corpus outside timed requests. Pair replay needs all source IDs and the same corpus. The final archive diagnostic needs the private historical bundle, reads arrays and CSV/JSON only, and reranks fixed shortlists without a database. The database lifecycle test is opt-in. Point both `DATABASE_URL` and `DB_TEST_NAME` at a **new, empty, disposable** loopback database named `newsrec_probe_` followed by 12 lowercase hexadecimal characters. Its fixtures create tables. For a separate synthetic test use a second empty loopback probe and run the following once before the benchmark.

~~~powershell
.\venv\Scripts\python.exe -c "from db.connection import engine; from live_pipline_v2.scale_fixture import build_fixture; build_fixture(engine)"
~~~

### Initial laptop measurements on 13 December 2026

The synthetic corpus had 100,000 clustered vectors, short generated headlines, two entities each and frequent common terms. The initial fixture took 227 seconds to generate, publish and index. That excludes real inference. Tables and indexes took 608,919,552 bytes, including 204,808,192 bytes for HNSW. Budget additional space for real metadata, larger postings, WAL, free space, maintenance and backups. The fixture was built before the final stop-word and plural normalization edits. The final request code ran against those stored synthetic features.

The last warm runs used 30 warm-ups and 500 timed top-five requests per row. The HTTP test used one local Uvicorn process and persistent loopback connections. Each HTTP response returned five results. All runs had zero errors. Earlier repeat runs with four clients measured HTTP p95 up to 30.39 ms.

| Path | Clients | p50 ms | p95 ms | p99 ms | Requests/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool, SQL, ranking and commit | 1 | 6.51 | 7.57 | 8.45 | 149.61 |
| Pool, SQL, ranking and commit | 4 | 12.72 | 15.85 | 16.69 | 314.92 |
| Local HTTP | 1 | 8.61 | 9.17 | 9.78 | 115.09 |
| Local HTTP | 4 | 20.25 | 25.71 | 28.06 | 194.72 |

EXPLAIN ANALYZE showed HNSW and the postings primary key. Only small PostgreSQL catalogs had sequential scans. The largest pool observed was 58 candidates. On 50 queries, raw ANN recall@10 against exact cosine was 92.8%, 96.4%, 96.8% and 97.4% at search widths 64, 128, 200 and 320 respectively. Width 128 retained most of the gain at a lower cost than 320. This measures neighbor recovery, independently of editorial relevance. A further 500 four-client service calls overlapped 30 publish/edit/withdraw cycles without lookup errors. A small full-database pg_dump/pg_restore test preserved the top four results.

### Initial real stories and decision

A loopback CPU execution of the Live Kaggle notebook worker processed 445 archived stories in about 480 seconds. The second pass changed zero. Of 445, 442 had retained names and 33 had event keys. Local testing used the notebook model code with cached weights. Kaggle GPU throughput, Render, RDS and real cloud costs remain unmeasured.

The 215 partial labels cover 60 source articles and only 15 sources with a known direct match. These examples informed tuning, so this is a development check. The Live row comes from the [earlier replay](LIVE_ENTITY_L2.md). Feature preparation and coverage differ.

| Method | Direct pairs in top five | Direct MRR@5 | Labeled background | Explicitly unrelated | Empty sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live PostgreSQL with typed entities | 22/22 | 0.9667 | 50 | 6 | 8 |
| V2 | 22/22 | 1.0000 | 39 | 1 | 13 |

V2 also returned 35 known other-event or location mismatches, 21 unjudged results and one uncertain result. The one explicitly unrelated result is a narrower label than the total number of poor matches. Some rolling deadlines and geographic variants remain difficult.

On the separate historical AI-draft diagnostic, only 11 of 20 ten-candidate groups had a positive gain. NDCG@5 was **0.6676 for V2**, 0.8519 for the archived dense/BM25 proxy and 0.7539 for the archived selected model. V2 retained 14 of 17 direct pairs in those top fives. The archive has different preprocessing and partial evidence. This comparison checks ranking on fixed candidate sets and penalizes omissions. Both samples have been inspected during development.

**Keep Live as the default.** Shadow V2 on a production-shaped, time-separated corpus with independent newsroom labels, including stories with no valid match. Compare the current engine, V2 and a BM25-assisted alternative at matched coverage and measure direct recall, NDCG, wrong-event rate, freshness, p95/p99 and database CPU at peak concurrency. Check cold reads and scheduled stories since future articles can occupy ANN slots before filtering. Test new publications, takedowns, restore and index health under sustained traffic. No production cost or quality advantage is established yet.

For AWS, build locally using a compatible PostgreSQL and pgvector pair, take a backup of just the V2 schema, including its data and index definitions with `pg_dump -Fc -n live_pipline_v2`, and provision the vector extension separately on the destination. Restore into a clean staging database with `pg_restore --no-owner --no-acl --exit-on-error`. Recreate grants, analyze, verify counts and compare a fixed sample before enabling any traffic. The full-database restore test above did not exercise AWS. Roll back by routing requests to the existing Live path and disabling the V2 flag on restart. Keep the old database available during cutover.
