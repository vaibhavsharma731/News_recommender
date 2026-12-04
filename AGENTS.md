# AGENTS.md — NewsRec Development Guide

This file applies to the whole repository. Treat the current code and migrations as the source of truth; do not revive behavior from old design notes or database snapshots.

## System shape

- The application is FastAPI + SQLAlchemy/PostgreSQL/pgvector with a vanilla HTML/CSS/JS frontend. Run it with `python api/server.py` (port `5000` unless `PORT` is set).
- `api/server.py` owns application startup and reader endpoints. Feature routers are `api/editor_routes.py`, `api/dataset_routes.py`, `api/model_routes.py`, and `api/monitoring_routes.py`.
- `config.py` is the only home for model identifiers, retrieval/ranking weights, token budgets, cutoffs, and pipeline-version inputs.
- `src/data_loader.py` is the authoritative CSV cleaning and text-composition implementation. Reuse `clean_dataframe()` for cached ingestion and `clean_dataframe_live()` for live ingestion.
- Reuse the canonical shared modules: `src/scoring.py` for score blending, boosts, signal agreement, and MMR; `src/calibration.py` for confidence; `src/evidence.py` for deterministic explanations; `src/taxonomy.py` and `src/story_signals.py` for normalized metadata.
- Database access belongs in `db/repository.py`; dataset lifecycle belongs in `db/dataset_repository.py`. Use `ArticleRepository.corpus_rows()` instead of creating another ORM-to-engine mapping.
- Models are acquired lazily through `src/model_registry.py`. Startup must not eagerly download or load neural models.

## Dataset isolation and schemas

Only two pipeline types exist: `cached` and `live`.

- `public.datasets` is the dataset registry. `public.execution_records` and `public.execution_stages` hold cross-dataset monitoring. The other `public` ORM tables are empty templates, not a user corpus.
- Every user dataset has its own PostgreSQL schema. Resolve it through `DatasetRepository`; never interpolate an unchecked schema name.
- Before ORM or SQL work on a dataset, call `set_search_path(db, schema_name)`. The connection checkout hook reapplies the thread-local schema plus `public`; do not bypass this mechanism.
- The compatibility dataset ID `default` resolves to the oldest cached dataset. Preserve that alias for existing clients.
- `ensure_schema()` migrates shared tables and all registered isolated schemas. Dataset create, clone, delete, and ingestion operations must remain transactional and must call `invalidate_dataset_runtime()` after successful mutation.
- Cloning copies articles and optional embeddings, but not stored recommendations. Deleting a dataset drops only its validated isolated schema and registry entry.

Common per-dataset tables:

- `articles`: content and taxonomy, traffic fields, editorial links, normalized story identifiers/terms/events/election years, derived retrieval texts and token metadata, a `vector(384)` embedding, and timestamps.
- `ingestion_jobs`: file, pipeline/version/strategy, status, progress, messages, errors, and timestamps.

Cached schemas additionally contain:

- `article_recommendations`: ranked source/candidate pairs, raw/final ranks, calibrated and boosted scores, reranker score, pipeline version, method, and JSON evidence. Each schema owns an independent ID sequence.
- `recommendation_candidate_cache`: the wider candidate shortlist used by incremental reverse refresh.
- Normal section/date indexes. Do not duplicate the live-only corpus HNSW/GIN structures here.

Live schemas instead contain:

- No `article_recommendations` table.
- HNSW embedding and GIN text/identifier indexes, `article_story_search` with synchronization triggers, and normalized bidirectional `article_links`.

When changing models or tables, update `db/models.py`, the idempotent migration logic in `db/connection.py`, schema creation/clone behavior, serializers, and tests together.

## Recommendation pipelines

### Cached precompute

`db/pipeline.py` implements cached ingestion:

1. Clean and deduplicate with `clean_dataframe()`.
2. Upsert articles and embed only new, changed, or missing rows.
3. Build bounded BM25 and dense/RRF candidates, apply the configured candidate quotas, and cross-encode the shortlist.
4. Use the shared blend, taxonomy-aware boosts, MMR, calibration, and evidence code to persist the top 10.
5. Store the wider candidate cache and run bounded reverse refresh for affected older articles, reusing only version-compatible pair scores.

For the normal article-to-article `hybrid+rerank` request with boosts enabled and `top_k <= 10`, `api/server.py` serves saved rows directly. Other cached searches/methods may lazily construct the in-memory `src.recommender.Recommender` from stored rows and vectors. A pipeline-version change may force recomputation; do not mix recommendation scores from different versions.

### Live retrieval

Live ingestion uses `clean_dataframe_live()`, stores embeddings and story metadata, and never cross-encodes or writes precomputed recommendation rows.

- Live article-to-article serving is zero-model and PostgreSQL-backed. `ArticleRepository.retrieve_live_story_candidates()` merges adaptive exact/HNSW dense, compact GIN lexical, identifier-overlap, and editorial-link branches; eligibility is applied before freshness, then shared boosts/MMR/calibration are used.
- Weak live candidates may legitimately produce fewer than `top_k` results or none. Never pad the related list; the optional same-section trending fallback is a separately labelled response block.
- A live dataset must never build a corpus-sized in-memory `Recommender`.
- Live free-text search is different: model-gated endpoints may embed the query and, for `hybrid+rerank`, rerank only the bounded PostgreSQL candidate pool.
- Use `scripts/backfill_story_metadata.py` to populate story metadata for an existing live schema; it is resumable and must not re-embed articles.

## API conventions

- Reader routes live under `/api`; database/editor routes under `/api/db`; dataset, model, and monitoring routes stay in their dedicated routers.
- Use Pydantic request models, `HTTPException(detail=...)`, and JSON responses. Preserve existing status codes and response keys used by the frontend.
- Accept and resolve a dataset ID for dataset-specific work. Never silently query `public` as a content dataset.
- Keep database fields snake_case. Article API objects intentionally expose compatibility names such as `pageViews` and `uniqueUsers`; do not rename existing public fields without a compatibility layer.
- Preserve recommendation payload fields (`article`, scores, confidence, ranks, reason/evidence, timings) and keep `fallback` distinct from `recommendations`.
- Model-dependent endpoints must use `require_models`; `NEWSREC_NEURAL=0` remains the supported light mode.
- Ingestion endpoints return a `job_id`; the UI polls `/api/db/jobs/{id}`. Preserve the `STAGE:<NAME>|<message>` job-message protocol and cancellation/rollback behavior.
- Put new frontend HTTP calls in `frontend/js/api.js`, including its existing error normalization, rather than scattering `fetch()` calls.
- Response caches are dataset- and pipeline-aware. Invalidate cached responses and lazy engines after every successful dataset mutation.

## Frontend conventions

- The frontend has no bundler or framework. Preserve DOM IDs, global module names, and the explicit load order in `frontend/index.html`.
- CSS order is: `variables`, `base`, `layout`, `sidebar`, `header`, `hero`, `cards`, `tabs`, `rightpanel`, `search`, `toast`, `animations`, `editor`, `evaluator`, `monitoring`, `compare`, `archive`.
- JS order is: `api`, `state`, `ui`, `evaluator`, `hero`, `tabs`, `hybrid_lab`, `editor`, `monitoring`, `compare`, `archive_navigator`, `app`. Keep `app.js` last.
- Centralize colors, spacing, glass surfaces, shadows, and light-theme overrides in `frontend/css/variables.css`. Avoid per-component copies of design tokens.
- Escape all database/user text before inserting it through `innerHTML`; reuse the existing `escHtml`/`escapeHtml` helpers.
- Preserve the separate application-role navigation and reader-tab navigation. Theme and role choices are persisted in `localStorage`.
- Static CSS/JS intentionally use `Cache-Control: no-cache` so edits revalidate during development.

## Performance invariants

- Keep cached article lookups as direct indexed joins; their code path is designed for sub-5 ms service. The in-process response cache is a bounded TTL/LRU intended to make hot hits sub-millisecond.
- Keep live retrieval in PostgreSQL and bounded: branch limit `50`, final candidate cap `80`, exact KNN only after the capped metadata probe proves the filtered pool is within `LIVE_EXACT_KNN_MAX_ROWS`, and bounded HNSW otherwise. Filtered HNSW uses a materialized relaxed scan followed by exact reordering. Do not add full-corpus Python scans or request-time model work to live article-to-article serving.
- `tests/test_industrial_live_pipeline.py` enforces a `<200 ms` database hybrid-search regression limit on its fixture.
- Preserve streaming/chunked ingestion and bounded embedding batches. Current upload limits are separately configurable for cached (`NEWSREC_MAX_UPLOAD_MB`, default 50 MB) and live (`NEWSREC_MAX_LIVE_UPLOAD_MB`, default 600 MB).
- Avoid N+1 queries, unbounded candidate expansion, eager corpus/model loading, and per-card `backdrop-filter` layers. Benchmark retrieval changes with the scripts under `scripts/`.

## Development and verification

Use the repository virtual environment when present:

```powershell
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m compileall api db src
Get-ChildItem frontend/js/*.js | ForEach-Object { node --check $_.FullName }
```

Focused suites:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_cached_precompute.py tests/test_stage2_regression.py tests/test_strategy_e.py -q
.\venv\Scripts\python.exe -m pytest tests/test_dataset_isolation.py tests/test_two_pipeline_separation.py tests/test_live_story_ranking.py -q
.\venv\Scripts\python.exe -m pytest tests/test_model_activation.py tests/test_pipeline_c_migration.py -q
```

PostgreSQL/pgvector must be available for database integration tests. Tests create and drop isolated schemas; never point them at irreplaceable data. Neural tests may activate or download the pinned Hugging Face models. For a model-free development server:

```powershell
$env:NEWSREC_NEURAL = "0"
.\venv\Scripts\python.exe api/server.py
```

## Change discipline

- Reuse existing loaders, repositories, scoring, evidence, taxonomy, model registry, and UI helpers before introducing another abstraction.
- Preserve backward-compatible routes, the `default` dataset alias, response fields, environment variables, and light mode unless a migration is explicitly part of the change.
- Prefer standard-library or existing dependencies. Add a package only when the repository cannot meet the requirement cleanly without it, and update `requirements.txt` plus tests.
- Do not add paid AI APIs or require external LLM services. Explanations are deterministic, models run locally, and the optional remote model URL is for a self-hosted worker with local fallback.
- Keep model revisions pinned and include ranking-affecting settings in `get_pipeline_version()`.
- Never commit datasets, model caches, credentials, generated benchmark output, or local environment files.
