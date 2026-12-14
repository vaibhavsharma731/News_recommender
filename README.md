# 📰 Indian Express AI News Recommendation Platform (NewsRec v2.0)

> **High-Precision Multi-Modal News Recommendation System**  
> Powered by **FastAPI + PostgreSQL/pgvector + BGE-Small (384-D) + MiniLM cross-encoder + Okapi BM25**.

Choose a [Kaggle or Colab notebook by pipeline](deploy/README.md). For **Live V2-C**, see the [local dashboard, worker setup and production review](docs/LIVE_V2C.md). Open **Computation → Backend processing → Live V2-C** to build its index and **Live V2-C → Run live** to test recommendations. The [generic V2 CLI and research API](docs/LIVE_PIPLINE_V2.md) share its V2 schema. Registered Live and Precompute keep their own data.

---

## ⚡ Overview

The Indian Express newsroom can read saved recommendations for a cached dataset, rank related stories in a live archive, or run a text search. The dataset registry selects the pipeline.

Cached ingestion combines lexical keyword retrieval (**Okapi BM25**), dense semantic vector retrieval (**BAAI/bge-small-en-v1.5, 384-D**), and a deep Transformer Cross-Encoder reranker (**cross-encoder/ms-marco-MiniLM-L4-v2**) into a unified ranking cascade with editorial boosting, Maximum Marginal Relevance (MMR) diversification, and Platt-scaled calibrated confidence scores.

### Key Architectural Highlights

- **384-Dimensional Dense Embeddings (Pipeline C)**: Both active pipelines store 384-dimensional vectors produced by `BAAI/bge-small-en-v1.5`.
- **Candidate Quota Architecture (12 RRF + 5 Dense + 3 BM25)**: Ensures balanced multi-modal representation across cross-encoder scoring pools, preventing dense or lexical mono-cultures.
- **Calibrated Tri-Modal Scoring Blend**:
  $$\text{Relevance} = 0.55 \cdot \text{Reranker}_{\text{prob}} + 0.15 \cdot \text{BM25}_{\text{norm}} + 0.30 \cdot \text{Dense}_{\text{norm}}$$
- **Strategy E Beat-Aware Domain Multipliers**: Distinguishes **Umbrella beats** (e.g. *cities*, *world*, *india*) from **Focused beats** (e.g. *explained*, *business*, *technology*, *lifestyle*), preventing local municipal drift while reinforcing domain-specific reporting depth.
- **Signal Corroboration**: Evaluates multi-modal signal consensus (BM25, Dense, Cross-Encoder) to award agreement adjustments (1 to 3 signals corroborated).
- **Dual Pipeline Reader View**: Reader provides separate workspaces for saved recommendations and live archive retrieval.
- **Reverse-Push Incremental Ingestion**: When new batches are uploaded, old articles are automatically and symmetrically refreshed without requiring a full corpus rebuild.

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/vaibhavsharma731/News_recommender.git
cd News_recommender

# Create and activate Python virtual environment
python -m venv venv
# On Windows PowerShell:
venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Database Configuration

Ensure PostgreSQL (with the `pgvector` extension) is running. Configure your connection in `.env`:

```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/news_recommender
NEWSREC_NEURAL=1
```

### 3. Launch Server

```bash
python api/server.py
```

Open **http://localhost:5000** in your web browser. The modern vanilla JS frontend is served automatically by FastAPI.

The server starts with neural models off. You can browse saved recommendations and
use live related articles immediately. For ingestion or neural search, click
**Model On** in the top bar. For the managed notebook route, choose a pipeline under [Computation → Backend processing → Optional model worker](deploy/README.md#settings-and-notebook-control) and click **Start model worker**. Once the header shows **Online**, select the destination database and CSV. For Kaggle CPU and GPU execution with direct database writes, leave the worker stopped and use [Computation → Full Kaggle job](deploy/README.md#full-csv-jobs-on-kaggle).
For a manual Kaggle connection, set `REMOTE_MODEL_URL` in
`.env` to your running worker's URL before starting the server. Set
`REMOTE_MODEL_TOKEN` if the worker requires one. Activation checks the worker
with a small embedding request and falls back to the local CPU if needed.
The reranker loads on its first use. Restarting the server returns it to models off.

> **Lightweight Fallback (No GPU / No Neural Downloads)**:  
> If you wish to run in lightweight mode without downloading PyTorch neural models:
> ```bash
> $env:NEWSREC_NEURAL="0"; python api/server.py
> ```

---

## ⚙️ Core Tunables & Configuration (`config.py`)

All production hyperparameters are centrally controlled in [`config.py`](config.py):

| Parameter | Current Value | Description |
|---|:---:|---|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | 384-d unit-normalized dense embeddings (pinned SHA `5c38ec7c...`) |
| `EMBEDDING_DIM` | `384` | Dense vector dimension stored in PostgreSQL `vector(384)` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L4-v2` | Transformer Cross-Encoder for pair scoring (pinned SHA `777b2f36...`) |
| `WEIGHT_RERANK` | `0.55` | Primary weight assigned to Cross-Encoder probability |
| `WEIGHT_BM25` | `0.15` | Weight for Okapi BM25 keyword score |
| `WEIGHT_DENSE` | `0.30` | Weight for dense cosine similarity |
| `N_RETRIEVE` | `50` | Initial retrieval candidate count per branch |
| `N_CANDIDATES` | `40` | Total candidates fed into the Cross-Encoder |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `TOP_K` | `10` | Final recommendations surfaced to readers |
| `MMR_LAMBDA` | `0.91` | Diversity trade-off parameter (relevance vs novelty) |
| `MMR_THETA` | `0.76` | Cosine similarity threshold for MMR diversity penalty |
| `SECTION_BOOST_FOCUSED` | `1.10` | Same-section multiplier for focused vertical beats (+10%) |
| `SECTION_BOOST_UMBRELLA` | `1.02` | Same-section multiplier for umbrella/city beats (+2%) |
| `SUBSECTION_BOOST_FOCUSED` | `1.05` | Same-subsection multiplier for focused beats (+5%) |
| `POPULARITY_BOOST_MULT` | `1.015` | Log-scaled page view popularity boost (+1.5% max) |
| `RECENCY_MAX_BOOST_MULT` | `1.040` | Source-date recency boost with section-tiered half-lives (+4.0% max) |

---

## Finding your way through the code

| If you want to understand… | Start here |
| --- | --- |
| How the app starts and selects a backend or database | [Laptop API](api/server.py), [Render entry point](api/production_server.py), [store routing](api/store_routing.py) |
| What a recommendation request accepts and what gets cached | [Request fields and feature switches](api/recommendations/contracts.py), [response cache](api/recommendations/cache.py), [HTTP handler](api/server.py) |
| Why a live article was selected and how its score changed | [Retrieval, eligibility, baseline scoring and evidence](api/recommendations/live_story.py), [optional entity and Level 2 adjustments](api/recommendations/enrichment.py), [candidate queries](db/repository.py) |
| How saved recommendations are built and refreshed | [Editor routes](api/editor_routes.py), [ingestion and reverse updates](db/pipeline.py), [shared scoring functions](src/scoring.py) |
| Where a browser interaction goes | [Page shell and script order](frontend/index.html), [role navigation](frontend/js/app.js), [Overview](frontend/js/overview.js), [API client](frontend/js/api.js) |
| Which settings, models and tests apply | [Configuration](config.py), [feature switches and prerequisites](plugins/newsrec-context/skills/newsrec-guide/references/features.md), [tests](tests/) |
| Which dependencies to install | [Development and local inference](requirements.txt), [Render serving dependencies](requirements-serving.txt) |

The [NewsRec guide](plugins/newsrec-context/skills/newsrec-guide/SKILL.md) indexes the repository and includes a symbol lookup. Its [architecture map](plugins/newsrec-context/skills/newsrec-guide/references/architecture.md) traces both pipelines from the browser to storage.

## How an article request reaches its results

```mermaid
flowchart TD
    A["POST /api/recommend"] --> B["Resolve dataset, check response cache"]
    B -->|Cache hit| R["Return results"]
    B -->|Miss or fresh live run| C{"Dataset pipeline"}
    C -->|Cached| D{"Eligible for saved results?"}
    D -->|Yes| E["Read precomputed rows"]
    D -->|No| F["In-memory or database-backed ranking"]
    C -->|Live| G["Retrieve candidates from the archive"]
    G --> H["Qualify stories and score eligible candidates"]
    H --> I["Apply requested enrichment, diversity and calibration"]
    E --> R
    F --> R
    I --> R
```

Cached ingestion computes article recommendations in advance. A standard cached article request reads saved ranks, confidence and evidence. The live article path works with stored vectors, lexical signals and editorial links. It can run with inference workers inactive. Free-text search follows a separate path because a dense search needs an embedding for the new query.

---

## 📈 Evaluation & Testing

Run the full evaluation suite:

```bash
# Run the full test suite
python -m pytest tests/ -v --ignore=tests/test_stage2_regression.py

# Run interactive evaluation across beats
python evaluate.py
```

### Live archive story retrieval

Live article-to-article requests are model-free at request time. Stored vectors use
exact cosine KNN when a capped metadata probe proves the filtered pool is small, and
bounded PostgreSQL HNSW otherwise. Indexed story terms, identifiers, and bidirectional
editorial links provide complementary candidates. Eligibility is applied before
freshness, so weak recent articles are not allowed into the related list. The adaptive
cutoff and HNSW budgets live in `config.py`.

Each live schema keeps word positions and occurrence counts in `article_story_search`.
Startup builds it once from stored story terms, and database triggers keep it in sync with article writes.
The reader's **Run live** button bypasses the recommendation cache. Use `--fresh` to measure the same behavior over HTTP.

After deploying the schema migration, backfill an existing live dataset without
re-embedding it:

```bash
python scripts/backfill_story_metadata.py --dataset <dataset-id> --batch-size 500
python scripts/explain_live_retrieval.py --dataset <dataset-id> --article-id <id>
python scripts/benchmark_live_story.py --dataset <dataset-id> --article-id <id> --fresh --requests 200 --concurrency 8
python scripts/evaluate_live_judgments.py judgments.jsonl
```

See the [repository instructions](AGENTS.md) for maintaining the NewsRec guide when a component changes.

---

## 🛡️ License

Proprietary — Developed for Indian Express AI News Recommendation Platform.


## Cached precomputation workspace

Editor Studio has two workspaces: Cached Precomputation and Live Computation. Cached
datasets use `pipeline_type=cached`, their own PostgreSQL schema, and a persisted
`recommendation_candidate_cache`. Cached shortlist maintenance is the only supported
precompute strategy; the removed traditional/legacy pipeline and its public-schema
corpus are no longer exposed by the API or UI. Reader and Pipeline Comparison select
isolated cached datasets directly.

Cloning articles with embeddings is useful for recommendation comparisons, but removes
embedding work and does not reproduce the timing of a fresh upload. Re-uploading an
unchanged completed batch can skip work and is not a valid fresh-ingestion benchmark.
Historical jobs without stage telemetry display "not recorded", not zero.

Cached reverse maintenance reuses neural pair scores, refreshes keyword scores and
source normalization within a bounded pool, and avoids corpus-sized score arrays.
It retains published candidates before filling its reserve. Version-mismatched fallback
scores are recomputed; historical retrieval ranks are not asserted as current corpus
ranks. Incoming reverse discovery remains dense top-20 and incoming pairs are capped
at 20 per old source. This approximation may miss candidates a full rebuild finds;
no measured accuracy or end-to-end speed improvement is claimed without a paired run.
Cached uploads invalidate the dataset's response/engine caches; fallback search engines
are rebuilt on demand rather than redundantly at the end of every upload.

Regression checks:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -p test_cached_precompute.py -v
.\venv\Scripts\python.exe tests/test_stage2_regression.py
node --check frontend/js/editor.js
```


### Live feature relevance and latency verification (2026-11-23)

For live source `3313533` (the Mukesh Ambani property feature), the previous event
eligibility rules rejected retrieved property articles because the source had no
crime/election/policy event label. The remaining result passed an overly broad
candidate-policy fallback. Feature matching now requires cosine >= 0.80 plus two
independent headline/summary lexical signals; a shared multiword name counts as one
signal. Identifier/election conflicts still take precedence. No models run at request
time. This is a deterministic heuristic, not an evaluated corpus-wide accuracy claim.

Every retained candidate with a stored vector now receives its exact cosine, even
when discovered only by a lexical/identifier/editorial branch. This does not invent
an HNSW branch vote. Named-subject lexical searches use subject-and-context queries
instead of broad OR queries over common words. HNSW remains an independent branch.
The narrower lexical query can change recall; it is not claimed equivalent to the
old OR query. Freshness/metadata have smaller weights, and MMR selects a diverse set
which is displayed in final-score order.

Observed on `live_live_db1_79de60`: 1 result before; 15 eligible candidates and 10
results after. The top three cover Ambani houses, real estate holdings, and global
luxury properties. Ten repeated direct computations had ~34 ms median total,
~2.3 ms HNSW and ~8.6 ms lexical; five warm HTTP test-client requests bypassing
response caching had ~41 ms median wall time. Previous warm lexical queries took
~46-49 ms (one EXPLAIN measured 223 ms). Measurements are local, not service SLOs.

A first-access run still measured ~682 ms total including ~400 ms HNSW. The existing
HNSW index is ~986 MB and PostgreSQL shared_buffers is 128 MB; cache residency and
I/O remain a latency risk. Database memory settings were not changed or the service
restarted. ef_search=64 preserved the top 50 versus 100 on five related sources,
but the sample is too narrow to justify lowering recall across the whole archive;
the existing search budget is retained.

Validation: 25 tests passed across live-story and cached-precompute suites, plus
fresh HTTP requests on the real source. No re-embedding or metadata backfill is
needed for these request-time changes. Restart the application to load the code.


### Follow-up: distinct-article latency and database readiness

The same-article warm numbers above are NOT representative of browsing different
articles. Actual HTTP requests through `python api/server.py` reproduced roughly
470-1508 ms, and another distinct-source sample reached 2032 ms. HNSW was usually
the largest stage. An EXPLAIN sample attributed 43.1 of 47.5 ms to shared-block read
I/O. Reading relations into the OS cache alone did not resolve this workload.

Application startup now leaves neural engines/tokenizers lazy and warms the live
HNSW index, compact lexical table and its indexes into PostgreSQL shared buffers.
Warmup runs before startup completes, so a cold start may take longer. It is skipped
with an explicit state if the relations exceed 75% of shared_buffers, the extension
is absent, or NEWSREC_WARM_LIVE_INDEXES=0. `/api/status` exposes `live_search_cache`;
live responses also include it in `retrieval_diagnostics.database_cache`. This is
startup readiness information, not a promise of continued page residency.

On this machine pg_prewarm was installed and ALTER SYSTEM saved shared_buffers=2GB
(previously 128MB) for the approximately 1353 MB of live search relations. Windows
denied the agent permission to restart postgresql-x64-18. The setting therefore
requires a PostgreSQL service restart from Administrator PowerShell:

```powershell
Restart-Service postgresql-x64-18
.\venv\Scripts\python.exe api/server.py
```

Wait for application startup to finish. Then measure distinct sources without the
response cache:

```powershell
.\venv\Scripts\python.exe scripts/benchmark_live_latency.py --dataset live_live_db1_79de60 --sample 20
```

No HNSW recall settings, embeddings or recommendation thresholds were changed by
this latency follow-up. Post-restart latency has not yet been measured. Increasing
shared buffers uses additional RAM; the automatic warmup budget spans all registered
live datasets and will skip if their combined search relations do not fit.


### Distinct-article latency on November 24, 2026

On the 505k-article live archive, PostgreSQL now has 2 GB of shared buffers and
startup prewarm covers 1,353 MB of search relations. Warmup still left long
lexical ranking spikes. One execution plan spent 3.63 seconds ranking a query
with 3,832 matches, even with every reported buffer access a hit.

The focused lexical branch still evaluates all matching documents. Documents
with the same query words at the same positions share a PostgreSQL cover-density
score. The live section fallback uses an index in its existing popularity order.
The HNSW search budget, candidate limits, scoring weights, and eligibility
thresholds are the same.

| Fresh article requests, sequential on this laptop | Median | p95 | Maximum |
|---|---:|---:|---:|
| Original endpoint, 60 distinct sources before explicit prewarm | 655 ms | 2,224 ms | 4,164 ms |
| Original endpoint, same 60 after PostgreSQL prewarm | 270 ms | 1,806 ms | 3,272 ms |
| Optimized endpoint, same 60 after prewarm | 85 ms | 224 ms | 567 ms |
| Optimized localhost HTTP, 100 additional distinct sources | 142 ms | 256 ms | 388 ms |

The first three rows use the FastAPI test client with a fixed reference time,
including year and section filters. All 60 comparisons matched on candidate IDs,
eligible IDs, ordered recommendations, scores, evidence, and fallback items.
The last row includes network transport and response decoding. All four runs
bypassed the recommendation response cache. Disk residency and concurrent load
can change first-access times.


## Canonical editorial taxonomy audit (2026-11-23)

`src/taxonomy.py` owns CMS normalization, editorial identities, focused/umbrella
classification, aliases and decay assignments. Counts and representative headlines
informed classification; the decay tiers are editorial policy, not newly fitted
accuracy claims. Multipliers, blend weights, MMR parameters and Platt calibration
were not tuned. The live path now uses the existing canonical `boost_parts` formula
for metadata instead of its duplicate additive nudges, while retaining zero-model
story relevance and eligibility. This deliberate integration changes live ordering.

Audit results:

| Dataset | Articles | Sections | Nonempty subsection labels | Section coverage |
|---|---:|---:|---:|---:|
| Live | 505,354 | 97 | 0 | 99.999802% |
| Precomputed | 4,199 | 56 | 85 | 100% |

All observed nonempty labels map. One live article has no section; every live article
has an empty subsection. Missing metadata stays unknown and is never inferred from
article counts. High-volume means >=10,000 articles, mid-volume >=1,000; smaller
buckets are marked long-tail. Full distributions and aliases are exported to
`data/section_taxonomy_counts.csv` and `data/section_taxonomy_summary.json` by:

```powershell
.\venv\Scripts\python.exe scripts/audit_section_taxonomy.py
```

Normalization handles case, Unicode, HTML entities, spaces, underscores, hyphens,
known CMS prefixes/suffixes and trailing numeric variants only when they resolve to
a known identity. `3-things` is preserved; `opinions1234` is an explicit alias.
Distinct beats such as market and industry share a decay domain without becoming
the same section for matching boosts. Raw database slugs and API section filters
remain intact. Unknown future slugs use conservative umbrella/default decay and
appear in the audit rather than silently counting as covered.

Main audited assignments: breaking 0.25d; sports 1.5d; hard news/elections 2.5d;
business/economy/markets 4d; legal/education/careers 5d; features/lifestyle/opinion
7d; literature 10d. Existing specialized tiers such as entertainment 3d and horoscope
2d remain. `life` is a heterogeneous feed; `ipc` is pharmaceutical coverage in this
corpus (verified from titles), not a legal-code category. A known subsection supplies
its specific decay tier; otherwise the section applies. Live-blog override wins.

Forward precompute and cached reverse share `_rank_and_build` -> `boost_parts`; live
now calls the same canonical metadata function. Live popularity
normalization uses its bounded candidate pool plus source, while precompute uses
its corpus maximum. Thus identical inputs produce identical boosts, but the two
pipelines do not claim identical scores across different candidate contexts. The
normalization scope and canonical metadata boosts are exposed in live evidence.
Source-relative recency and all existing canonical multiplier formulas are preserved.

The complete taxonomy/alias/normalization fingerprint and effective half-life table
now participate in `get_pipeline_version()`. Response-cache generations clear when
that version changes. New requests cannot serve old-version stored rows as current;
the editor inspector retains historical rows and marks `requires_recompute`.
Ingestion detects stale stored versions even if the previous job has missing version
metadata, then schedules the existing full recommendation rebuild. The actual
candidate-cache table is `recommendation_candidate_cache`; its schema is unchanged,
and its existing version checks prevent reuse across the taxonomy revision. No old
scores are simply relabelled. The next ingestion may therefore take longer; existing
embeddings remain reusable. No archive-wide recompute was launched by this audit.
