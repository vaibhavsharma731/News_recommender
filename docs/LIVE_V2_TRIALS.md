# Live V2 ranking and model trials

Local development results, 13 December 2026. The [runbook](LIVE_PIPLINE_V2.md) covers activation, the original measurements and rollback. Reader and the registered Live and Precompute pipelines retain their own behavior. V2 stays opt-in.

The subsequent [V2-A through V2-D clustering comparison](LIVE_V2_CLUSTERING.md) uses this ranker as V2-A and reports separate fixed-list, database and HTTP measurements.

## What changed

A headline about a board exam can cover both classes 10 and 12. Another can mention only one class or use a date such as 10th May. `live_pipline_v2/events.py` checks explicit class sets before rejecting a pair. It also rejects contradictory state assembly and IPL fixture identifiers. It limits matches across different market sessions and breaking-news roundups after two days, and across weather and accident bulletins after seven days. Explicit editorial links can rescue a recurring bulletin. Conflicting identifiers, duplicate stories and repeated exam deadlines still override links.

`ranking.py` now recognizes supporting terms that move between a headline and summary. Recent paraphrases can qualify with less title overlap. Older matches require stronger evidence after 30 and 90 days unless linked or sharing an event key. The ordering score uses 0.60 cosine, 0.10 normalized title overlap, 0.20 normalized combined overlap, 0.02 per shared name up to two, 0.06 shared event key, 0.14 editorial link and 0.10 time decay. Inspect `support_terms` in reasons, and `recurring_bulletin` and `stale_evidence` in rejects. Scores can exceed one.

Existing V2 rows already contain the inputs. The revision requires no migration, new index, model download on the server or re-embedding. It adds no paid service. Publication remains the only stage running neural models. No separate clustering job is required.

## Quality and coverage

The Kaggle Live notebook worker ran locally on CPU with cached weights and a CSV built from 445 archived stories with limited body text. Its BGE and GLiNER publication rows were replayed using pgvector in a disposable database. The 215 partial pair judgments cover 60 sources. Only 15 sources have known direct matches. These are development examples.

| Version | Direct hits in top 5 | Direct MRR@5 | Useful background | Known poor | Empty sources | Unjudged | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial V2 | 22/22 | 1.0000 | 39 | 36 | 13 | 21 | 1 |
| Revised V2 | 22/22 | 1.0000 | 37 | 24 | 19 | 18 | 1 |

Known poor results include same subject but different event, repeated or parallel event, wrong location and explicitly unrelated. The revised counts were 8, 12, 4 and 0 respectively. Fewer results account for some of the improvement. No full-corpus precision claim follows from partial labels. The six additional empty sources need editorial review.

### Fixed candidate groups

The historical Level 2 bundle has AI draft labels, older features and a different candidate distribution. We used gains of 7 for same-event or follow-up, 3 for useful background and 0 otherwise. NDCG@5 averages groups with a positive judgment and penalizes missed candidates. Counts include every group. All splits have been inspected.

| Split | NDCG@5 before → after | Direct before → after | Background | Zero gain | Empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 0.8209 → 0.8147 | 215 → 214 | 63 → 61 | 434 → 411 | 50 → 46 |
| Validation, 40 groups | 0.7018 → 0.8076 | 28 → 36 | 11 → 12 | 37 → 30 | 7 → 4 |
| Diagnostic, 20 groups | 0.6676 → 0.8055 | 14 → 16 | 4 → 3 | 31 → 27 | 4 → 2 |

Only 11 diagnostic groups had positive gain. The historical dense/BM25 proxy scored **0.8519** on that diagnostic and the archived selected model scored **0.7539**. Their original lists always fill five positions. V2 still misses a direct match and loses some background coverage. Results on a new time-separated sample may differ.

The following comparisons use the same V2 admission and deduplication rules for each order. Every ordering returned 36 direct, 12 background and 30 zero-gain results on validation and 16, 3 and 27 on the diagnostic. Differences are small.

| Ordering | Validation NDCG@5 | Diagnostic NDCG@5 |
| --- | ---: | ---: |
| Revised V2 | 0.8076 | 0.8055 |
| Archived cosine | 0.7949 | 0.8156 |
| Title-weighted BM25 | 0.8007 | 0.7970 |
| 70% archived cosine, 30% BM25 | 0.8058 | 0.8011 |
| XGBoost LambdaMART | 0.8035 | 0.7984 |
| V2 plus maximum marginal relevance | 0.8058 | 0.8055 |
| BGE title and summary | 0.7967 | 0.7946 |
| MiniLM title and summary | 0.7993 | 0.7970 |
| Harvard Same Story title and summary | 0.7826 | 0.8055 |

BM25 used title terms twice, training document frequencies and normalization against the source. LambdaMART trained on 1,452 matched training pairs grouped by 331 sources. It is separate from the older Live classifier. Without filtering, LambdaMART achieved 0.9415 on validation but returned 137 zero-gain matches. The diversity trial penalized title token Jaccard overlap by 0.15. [NEWSCOPE](https://aclanthology.org/2025.emnlp-main.1722/) studies complementary information in more detail. This trial only tested a cheap proxy. [Hierarchical news clustering](https://aclanthology.org/2025.acl-long.124/) motivates separating individual events from broader topics. The local implementation checks explicit event evidence without training a hierarchy.

### Entity models

The common probe used 84 headlines, 138 reference entities, 14 labels, batch size four and exact character offsets. Repeated normalized surfaces count once per headline. Typed F1 maps party, company and sports team to organization, and tournament to event, on **both** sides. Thresholds were swept over 0.35, 0.50, 0.60, 0.70, 0.80 and 0.90 on this same set. A tuned score is exploratory.

| Extractor | Exact span F1 at 0.50 | Typed F1 at 0.50 | Best typed F1 | Cutoff |
| --- | ---: | ---: | ---: | ---: |
| [GLiNER Small v2.1](https://huggingface.co/urchade/gliner_small-v2.1) | 0.6486 | 0.5811 | 0.6316 | 0.70 |
| [GLiNER 2.5 Small](https://huggingface.co/fastino/gliner2.5-small-v1) | 0.5354 | 0.4246 | 0.4615 | 0.70 |
| [GLiNER 2.5 Base](https://huggingface.co/fastino/gliner2.5-base-v1) | 0.6181 | 0.5423 | 0.6160 | 0.90 |
| [GLiNER 2.5 Multi](https://huggingface.co/fastino/gliner2.5-multi-v1) | 0.6800 | 0.6000 | 0.6336 | 0.80 |

For a controlled downstream comparison, freeze the original worker vectors, replace only the entity input with predictions from the same title and description text, and run exact neighbors plus postings in memory. Results below show the default and headline-tuned cutoffs. All variants returned 22/22 known direct matches. The original worker uses a longer entity input and its own normalization.

| Entity input | Useful background | Known poor | Empty sources | CPU seconds for 445 leads |
| --- | ---: | ---: | ---: | ---: |
| No names | 33 | 21 | 21 | 0 |
| Small v2.1, 0.50 → 0.70 | 35 → 34 | 22 → 22 | 21 → 21 | 368 |
| 2.5 Small, 0.50 → 0.70 | 33 → 33 | 22 → 22 | 21 → 21 | 145 |
| 2.5 Base, 0.50 → 0.90 | 36 → 33 | 24 → 22 | 18 → 21 | 422 |
| 2.5 Multi, 0.50 → 0.80 | 33 → 33 | 23 → 22 | 20 → 21 | 633 |
| Original worker, 0.50 | 37 | 24 | 19 | Different input |

Base at 0.50 reduced direct MRR@5 to 0.9556. All other rows scored 1.0000. At 0.70 the full worker kept 36 background and 24 known poor. With shorter title and summary BGE vectors every extractor, including no names, scored 19/22 and MRR@5 of 0.8667 at both settings. Keep the pinned worker at 0.50. Multi's modest headline advantage did not justify its CPU use. Small 2.5 deserves another cost test if editorial review finds the lost background acceptable. Skipping names costs the least in this sample but would change V2 postings and reduce coverage. The offline ablation does not change CSV ingestion.

CPU numbers measure process time summed over threads in a single lead pass excluding load. The machine also ran other work. Wall times and GPU cost can differ. Some model loads emitted Transformers configuration and tokenizer compatibility warnings. Validate the chosen runtime, input preparation and offsets on the intended worker before any model migration.

### Encoders and other alternatives

Using only exact cosine on the same 445 titles and descriptions, [BGE Small](https://huggingface.co/BAAI/bge-small-en-v1.5) returned 20/22 direct pairs with MRR@5 of 0.8000, [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 22/22 with 0.8222 and [Same Story](https://huggingface.co/dell-research-harvard/same-story) 22/22 with 0.8889. All three retrieved 22/22 in the top 40. Same Story is promising for short text. Its 768 floats double raw vector bytes relative to 384. It showed no consistent advantage on the fixed lists. Keep the existing BGE worker and existing index.

[ReLiK](https://github.com/SapienzaNLP/relik) would add an entity linking index and [NuExtract 2B](https://huggingface.co/numind/NuExtract-2.0-2B/tree/main) adds a large generative model. These two were screened for resource requirements only. Their recommendation quality remains unknown.

## Local latency and cost

The [runbook](LIVE_PIPLINE_V2.md) describes the synthetic fixture and standalone server. A fresh 100,000-row build occupied 612,360,192 bytes including 204,808,192 bytes of HNSW. Both ANN and posting indexes were used. Only PostgreSQL catalogs had sequential scans. Raw ANN recall@10 against exact search was 94.8% on 50 checks. At most 57 candidates reached ranking. This fixture uses clustered vectors, short generated text and two names per article. Its timings exclude inference.

Each row used 30 warm-ups then 500 timed top-five calls with no result cache. HTTP used one local Uvicorn process with persistent connections. Each measured HTTP response contained five results. All 1,000 HTTP requests succeeded within 500 ms.

| Path | Clients | p50 ms | p95 ms | p99 ms | Max ms | Requests/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Database and ranking | 1 | 7.09 | 11.20 | 16.15 | — | 129.00 |
| Database and ranking | 4 | 16.56 | 24.56 | 31.82 | — | 228.06 |
| HTTP | 1 | 9.67 | 18.28 | 23.75 | 35.84 | 91.91 |
| HTTP | 4 | 23.99 | 30.09 | 34.98 | 69.12 | 162.16 |

The new CLI HTTP check also returned 60/60 successful responses within budget on the 445-row database during inference on the same laptop, p95 99.97 ms. Thirty queries returned an empty list. This sample uses hashed IDs, separate from the 60 labeled sources. A 200 response with no matches counts as available. Inspect `empty` for coverage. Percentiles include failures. Monitor `errors` and `successful_within_500ms` together. HTTP load is limited to eight concurrent lookups per server process, a 450 ms lookup budget and a 350 ms SQL timeout. Fast 503 responses count as failures.

With the V2 server on loopback port 8012 and the CLI pointed at the same staging database, run the following.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 benchmark --requests 500 --clients 1 --loopback-port 8012 --exact-checks 0
.\venv\Scripts\python.exe -m live_pipline_v2 benchmark --requests 500 --clients 4 --loopback-port 8012 --exact-checks 0
~~~

No cloud latency or cost guarantee follows. Check peak traffic, CPU, pool starvation, scheduled stories, cold starts and concurrent edits on production-shaped infrastructure. Review new and empty recommendations against independent newsroom judgments before switching traffic.

## Repeating the offline trials

Use a separate local environment. Inference used Python 3.13, CPU PyTorch 2.14.1, Transformers 5.19.0, Sentence Transformers 6.1.0, gliner2 2.2.0 and XGBoost 3.1.3 with the existing GLiNER environment for the baseline. Keep the weights and private inputs out of Git. No serving dependency changes are needed.

| Trial name | Local model snapshot revision |
| --- | --- |
| gliner | `4e091416cf7c3481db542c2a3d26156916f3a47f` |
| small | `b5d42bf7dc7d01c40304ae4ed43c2f13c325a75b` |
| base | `07d99c0ba5d15cb3b24e0a236fa99bdd4ef87a5c` |
| multi | `7b005274e82da37dcf1f5fd9d6a2ef413c6a004c` |
| bge | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| mini | `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` |
| harvard | `e9274cac590aada648e1541370b5fe33f3f6ab02` |

Use the frozen `scratch/entity_run/articles.json` sample and local Level 2 bundle. Run each extractor twice as shown for Multi and each encoder twice as shown for BGE. Substitute local snapshot paths. Results are written under `scratch/v2lab/`. The optional worker snapshot is a private JSONL file with one row per article as passed to V2 publication, including the embedding array and scored entities. Omit `--worker-rows` to run only lead comparisons. The in-memory calculation materializes a similarity matrix for the small sample. Use the database for scale tests.

~~~powershell
$archive = "newsrec_live_codex_research_bundle (1).zip"
python -m research.event_entity.v2_models multi "path\to\multi"
python -m research.event_entity.v2_models multi "path\to\multi" --sweep
python -m research.event_entity.v2_models bge "path\to\bge"
python -m research.event_entity.v2_models bge "path\to\bge" --archive $archive
python -m research.event_entity.v2_trials --tune --worker-rows scratch/v2lab/worker.jsonl
python -m research.event_entity.v2_rank_trials $archive
python -m research.event_entity.evaluate_v2_archive $archive
~~~
