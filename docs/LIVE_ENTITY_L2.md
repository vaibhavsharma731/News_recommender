# Live article ranking and the historical entity experiment

**Current Live behavior**

Live uses BGE embeddings, PostgreSQL keyword retrieval, story rules and editorial boosts. Live skips GLiNER extraction and stored entity adjustments, and it has no XGBoost reranker. Old entity switches have no effect. Starting a backfill returns HTTP 409. Historical records may still be present. Live V2-C uses [its own worker and index](LIVE_V2C.md).

## Historical reference

The following settings, commands and replay instructions describe the earlier implementation only. Reproducing the experiment requires a revision with the old ranking path.

All of this applies to the **Live** pipeline only. The Precompute pipeline, its
database layout, models, notebook, ranking and cache semantics are untouched.

## Components

| Piece | Where | Default |
| --- | --- | --- |
| GLiNER extraction (ingestion only) | `src/entities.py`, worker `/extract_entities` | ON (`NEWSREC_LIVE_ENTITY_EXTRACT=0` disables) |
| Stored entity ranking | `src/live_features.py::entity_adjustment` | ON (`NEWSREC_LIVE_ENTITY_RANK=0` disables by default) |
| Keyword scoring | `db/repository.py` | PostgreSQL GIN and `ts_rank_cd` |
| Entity storage | `<dataset schema>.article_entities` + `articles.entity_*` columns | created lazily |
| Resumable backfill | `POST /api/db/entities/backfill` | requires extraction ON |

Extraction and ranking have separate switches. Turning off ranking preserves
the stored entities. Extracting entities alone leaves the serving order unchanged.

## Which signal belongs where?

For the local build, ingest with BGE and GLiNER enabled and build the normal
PostgreSQL search index. The default Live article route reads the stored vector,
story clues and entities. It can serve these results with the GPU worker offline.
Free-text search remains separate and may need an embedding for a new query.

| Signal | Responsibility in Live article recommendations |
| --- | --- |
| BGE | Embed the prepared article during ingestion. Find semantic neighbors by vector distance. |
| Story rules | Extract story terms and case, election and event clues from text. Judge whether a candidate covers the same story. These rules work without GLiNER. |
| PostgreSQL text search | GIN finds matching documents for the story query. The default lexical score uses `ts_rank_cd`. |
| Stored GLiNER entities | Reward specific matching names of the same type after story checks. |

[PostgreSQL text ranks](https://www.postgresql.org/docs/18/textsearch-controls.html)
measure document-local evidence. Keyword matches earn one lexical vote during
[reciprocal rank fusion](https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking).
[Word-Entity Duet](https://arxiv.org/abs/1706.06636) motivates testing words
and entity evidence together. It does not validate this GLiNER setup for
Indian Express news. The replay below measures that question locally.

## Models and versions

- BGE stays `BAAI/bge-small-en-v1.5` at revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384 dimensions, 256 tokens.
- The only new neural model is `urchade/gliner_small-v2.1` at revision
  `4e091416cf7c3481db542c2a3d26156916f3a47f`.
- Extraction records a version string
  (`ENTITY_EXTRACTION_VERSION`, e.g. `gliner_small_v2_1_t0.5_v1`) per article, so
  a configured threshold, model or revision change makes prior rows stale.
  When using a remote worker, check its `/health` model and revision against
  the API configuration before importing. The notebook pins its own models.

## Combined `/process` endpoint contract

`POST /process` accepts independent text lists per stage, aligned with `ids`:

- `embedding_texts` - the exact token-budgeted `articles.text_embed` for BGE.
- `entity_texts` - the separately prepared GLiNER extraction text.
- `texts` - legacy single list, used for both stages only when the
  stage-specific list is absent (old clients).

The two stages still run concurrently on GPU 0 and GPU 1. BGE must never be
given the extraction text: its embedding is stored against the `text_embed`
fingerprint, so a vector computed from different text would be silently reused
on the next upload. `/embed` and `/process` therefore return equivalent BGE
vectors for identical embedding inputs.

### Repairing embeddings created by the old contract

Before the fix, `/process` embedded the extraction text for rows that also got
entity data. Identify and repair them narrowly (never rebuild the corpus):

1. `python scripts/repair_process_embeddings.py --dataset <id>` - dry run that
   counts articles with a non-NULL embedding and entity data (narrow further
   with `--since/--until` on `entity_extracted_at` and `--status`).
2. `python scripts/repair_process_embeddings.py --dataset <id> --apply` - NULLs
   only that cohort's `embedding` column in bounded committed batches.
3. `POST /api/db/preprocess-live {"dataset": "<id>"}` - the standard resumable
   worker re-embeds NULL rows from `text_embed`.

Rows embedded through the embed-only path are correct and must not be touched.

## Request flow for a selected Live article

1. Fetch up to 50 per branch for dense neighbors, focused keywords, specific
   identifiers and editorial links. Apply source exclusion, section, year and
   publication cutoff before the branch limits. Undated rows can pass the
   cutoff unless a year is required. Dense-only retrieval skips the other
   branches. Small filtered pools use exact vector search. Larger filtered
   pools use [iterative HNSW scans](https://github.com/pgvector/pgvector#filtering).
2. Find keyword matches with GIN and score them with `ts_rank_cd`. Relevance
   uses `score / (score + 0.10)` for a positive keyword score. The API reports
   `retrieval_diagnostics.lexical_method` as `ts_rank_cd` or `none`.
3. Merge with reciprocal rank fusion and branch reserves, keeping at most 80.
   Check duplicates, conflicts and story evidence. Broader-topic fallback
   requires at least two independent shared terms plus dense similarity of
   at least 0.72 or a positive lexical match in lexical-only mode. Numeric
   tokens alone and repeated parts of a name cannot meet the threshold.
   This fallback only fills vacancies and excludes case and election sources.
4. Compute relevance and optional editorial boosts. By default, one batch
   query reads current-version entities for successful extractions. A matching
   label and canonical key earns a bonus, capped at 8% by default. Locations,
   dates and acronyms are excluded. Conflicts can cancel up to five percentage
   points of the bonus. A missing match or zero strength leaves scores alone.
5. When enabled, MMR chooses a diverse set. Order it by final relevance,
   placing broader topics last. Optional confidence calibration changes the
   displayed value only. If slots remain, the API can return extra reading
   from the section separately from ranked matches.

Request controls include `retrieval_mode` (`hybrid`, `dense_only`,
`lexical_only`), `use_entity_ranking`, `entity_strength` (0–1), `use_boosts`,
`diversify` and `calibrate`.

In Hybrid Lab, **Pipeline default** sends `use_entity_ranking: null`.
**On** and **Off** override that choice for the run. At full strength a
qualifying match adds at most 8% with the standard configuration. If storage
is unavailable or no current source entities exist, ranking keeps the story
scores and reports the reason. Check `entity_diagnostics.requested` for the
resolved switch and `effective_settings.entity_status` for what happened.
Equivalent requests can share cached scores. Each response reports the
overrides sent by its own caller.

The response includes `requested_settings`, `effective_settings`,
`entity_diagnostics`, `timings.entity_ms` and per-result evidence of the
baseline score, baseline rank and entity adjustment. The feature cache token
includes extraction version, effective entity switch, strength and GLiNER
model and revision. Retired ranker fields sent by older clients are ignored.

## Storage and migration

- `db/connection.py` adds the `articles.entity_*` columns idempotently at
  startup, at dataset creation, and for every registered dataset schema.
- `article_entities` (`article_id, entity_key, surface, label, score,
  extraction_version, extracted_at`) lives per dataset schema with an
  article-id index and a (label, entity_key) index.
- Per-article state is `pending | ok | no_entities | failed`:
  `no_entities` is a success (an article may genuinely have no entities) and is
  never retried in a loop; `failed` stores an error type, never a request body.

## Resumable entity-only backfill

`POST /api/db/entities/backfill` with `{dataset, batch_size, limit, force,
retry_failed}` starts (or resumes) extraction:

- Select rows with missing or stale versions, missing status, pending work or
  requested retries. Force mode selects every article. A cursor advances by
  article ID so failures on one page cannot block later pages.
- Mark each page pending under `FOR UPDATE SKIP LOCKED` and commit before
  inference. Backfill reuses embeddings and updates extraction status in
  batches. Start a new run to pick up pending work after interruption.
- Monitor `live_entity_backfill` for the selected dataset.

Live CSV re-uploads compare BGE text and the bounded GLiNER input separately.
Each changed input invalidates its own prior result in the article upsert
transaction, including when extraction is disabled. Manual Live ingestion
returns HTTP 503 before publication if the vector is invalid. It stores a
valid vector and the GLiNER state in one transaction. A GLiNER failure leaves
the article searchable, returns `entity_status=failed` and records a partial
job in Monitoring. Run entity backfill to retry. `GET /api/live/features`
reports `current_complete` for successful current extractions, including
empty ones, and `current_with_entities` for articles marked successful with
a positive stored count. Actual serving also checks the entity rows.

Other endpoints: `GET /api/db/entities/stats?dataset=...` (coverage,
no_entities, failed, pending), `POST /api/db/entities/backfill/{job_id}/pause`.

## Offline experiments

`models/experimental_ranker/experimental_ranker.joblib` is imported verbatim
from the research bundle (SHA-256
`8d9a7083b61e64c98e7e3f27c62d642cf2cea825c43fcdc333867ac16e39221a`) together
with its `manifest.json` and `PROVENANCE.md`. It is never retrained here.

- Kind `five_class_xgboost`, 47 features in the artifact's `columns` order,
  classes `same_event, follow_up, useful_background, different_event,
  unrelated`, utility weights `(1, 1, 3/7, 0, 0)`.
- The training labels were AI drafts. Validation NDCG@5 improved from
  0.9326 to 0.9670, but held-out NDCG@5 fell from 0.8519 to 0.7539.
- `src/experimental_ranker.py` validates the offline artifact. Reproduction
  needs `xgboost==3.1.3` in a separate research environment.
- The registered Live article route no longer reads corpus BM25 statistics
  or loads the five-class model. The old environment switches have no effect.
  Schema setup and metadata backfill no longer install BM25 tables or triggers.
  Previously installed triggers may still run on writes. This change leaves
  existing database objects and stored articles intact.

## Entity controls

- Set `NEWSREC_LIVE_ENTITY_EXTRACT` to `1` or `0` and restart to change
  extraction. Stored entities remain readable when extraction is off.
- `NEWSREC_LIVE_ENTITY_RANK` selects the ranking default. An explicit
  `use_entity_ranking` value overrides it for a request.
- Resume a paused backfill with `force=false` to skip current rows.
- `scripts/benchmark_live_entity.py` compares ranking with entity adjustments
  off, at half strength and at full strength on fresh requests.

## Local replay on 13 December 2026

The BM25 rows describe the earlier experimental implementation. The replay used 445 archived articles, local BGE and GLiNER inference,
4,056 stored entity rows and 215 partially labeled pairs for 60 sources.
It used the same corrected retrieval code for every row. The first two
rows restore the previous broader-topic rule and previous entity adjustment.
All six variants retrieved, qualified and placed all 22 labeled same-event
or development pairs in their top five. Only 15 sources had any such pair.
MRR@5 averages the reciprocal rank of the first such match over those 15.

| Story rule and keyword scorer | Entity bonus | Direct MRR@5 | Background | Unrelated | Empty sources | Median / p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Previous, PostgreSQL | Off | 0.8778 | 62 | 12 | 5 | 25.64 / 53.41 |
| Previous, PostgreSQL | Previous | 0.9667 | 62 | 12 | 5 | 27.33 / 44.88 |
| Two terms, PostgreSQL | Off | 0.8778 | 50 | 6 | 8 | 24.06 / 30.49 |
| Two terms, PostgreSQL | Typed | 0.9667 | 50 | 6 | 8 | 25.02 / 31.00 |
| Two terms, BM25 | Off | 0.8778 | 49 | 6 | 8 | 31.53 / 38.42 |
| Two terms, BM25 | Typed | 0.9556 | 49 | 6 | 8 | 32.73 / 42.33 |

The stricter rule reduced total PostgreSQL recommendations from 196 to 153,
including a loss of 12 labeled background items. Unrelated counts above
refer only to the explicit `unrelated` label. Under the new PostgreSQL rule,
58 results had other-event labels and 17 were unjudged or uncertain. Empty
sources count the main story list before separate fallback suggestions.
The typed adjustment changed at least one candidate score for 36 sources.
It matched the earlier adjustment's MRR with fewer sources affected.

These judgments were drawn from prior outputs and used during tuning. The
sample lacks production popularity and editorial-link data. A single local
run measured the ranking function after source lookup, excluding HTTP.
The timings preceded the final removal of redundant schema lookups. They do
not predict latency for 500,000 articles or concurrent users.

### Replaying the current variants

Run this standalone from the repository root against a registered Live
dataset containing every judged ID. The script uses a read-only, repeatable
snapshot. The timestamp filters publication dates. Use a matching historical
database snapshot for historical corpus statistics and engagement counts.

```powershell
python -m research.event_entity.evaluate_live --dataset <dataset-id> --as-of 2026-12-13T00:00:00+00:00
```

The default pairs are in `research/event_entity/pair_reference.csv`. Pass
`--pairs path.csv` for new judgments with columns `source,candidate,relationship`.
The evaluator compares PostgreSQL retrieval with entity ranking off and on.
Check entity status counts before interpreting a comparison. The separate
`research/event_entity/compare_live_bm25.py` script compares only keyword
scores over one candidate pool on a local research copy. It writes
`bm25_lexical_ab.json` and does not reproduce the old end-to-end BM25 runs.

Before enabling an optional scorer by default, repeat on unseen, editor-reviewed
stories across sections and dates. Judge pooled results, track direct recall,
background coverage, other-event errors and empty lists, then load-test a
restored full-size database with concurrent reads and ingestion. Compare
latency percentiles, error rates, database CPU and memory against the baseline.
Keep the existing default if the evidence is inconclusive.

## Limitations

- Live article ranking reads stored vectors and entities. BGE also embeds new
  text searches.
- GPU worker throughput depends on the Kaggle runtime; run `/benchmark` after
  startup instead of trusting defaults.

## Historical artifact inputs

The offline helper expects the original 47 features, including dense cosine,
BM25 ratios, rare-word overlap, story and date signals, and typed entity
features. Supply the corresponding corpus statistics and candidate pool
when reproducing historical research. Percentiles depend on that pool.
Missing values are filled with 0.0 in the artifact's
exact column order. Non-finite feature values are replaced.
