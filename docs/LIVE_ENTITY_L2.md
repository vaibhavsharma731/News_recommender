# Live entity intelligence and the experimental 5-class ranker

All of this applies to the **Live** pipeline only. The Precompute pipeline, its
database layout, models, notebook, ranking and cache semantics are untouched.

## Components

| Piece | Where | Default |
| --- | --- | --- |
| GLiNER extraction (ingestion only) | `src/entities.py`, worker `/extract_entities` | OFF (`NEWSREC_LIVE_ENTITY_EXTRACT=1` enables) |
| Entity ranking adjustment | `src/live_features.py::entity_adjustment` | OFF (`NEWSREC_LIVE_ENTITY_RANK=1` enables) |
| Experimental 5-class ranker | `src/experimental_ranker.py`, `models/experimental_ranker/` | OFF (`NEWSREC_L2_ENABLED=1` enables), shadow-first |
| Entity storage | `<dataset schema>.article_entities` + `articles.entity_*` columns | created lazily |
| Resumable backfill | `POST /api/db/entities/backfill` | requires extraction ON |

The two switches are independent: turning ranking off never deletes extracted
entities, and extracting entities never changes ranking on its own.

## Models and versions

- BGE stays `BAAI/bge-small-en-v1.5` at revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384 dimensions, 256 tokens.
- The only new neural model is `urchade/gliner_small-v2.1` at revision
  `4e091416cf7c3481db542c2a3d26156916f3a47f`.
- Extraction records a version string
  (`ENTITY_EXTRACTION_VERSION`, e.g. `gliner_small_v2_1_t0.5_v1`) per article, so
  changing the threshold or model automatically makes rows stale and
  backfill-able without deleting anything.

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

## Request flow (never extracts)

1. Retrieve bounded candidates (unchanged HNSW/GIN/BM25/RRF path).
2. Eligibility, scoring, boosts (unchanged).
3. **One** `ANY(:ids)` query loads entities for the source plus all eligible
   candidates. No per-candidate lookup, no corpus scan.
4. Entity adjustment (if requested): bounded multiplier
   (`LIVE_ENTITY_MAX_BOOST` 8%, `LIVE_ENTITY_MAX_PENALTY` 5%), requires at least
   one shared entity; missing entity data is reported as unavailable, not
   guessed. Strength 0 is exactly OFF.
5. Experimental ranker (if requested): the 47 features are built in the
   artifact's own column order, one batched `predict_proba` on CPU, bounded
   blend with `LIVE_L2_MAX_INFLUENCE` (30%) using percentile-normalised
   utility. Shadow mode computes everything but never reorders.
   `influence == 0` is exactly OFF. Hard exclusions are applied before any of
   this and are never overridden.

Request fields (all optional; omitting them is byte-identical to the old
behaviour): `retrieval_mode` (`hybrid`/`dense_only`/`lexical_only`),
`use_entity_ranking`, `entity_strength` (0–1), `use_experimental_ranker`,
`experimental_influence` (0–0.30), `experimental_shadow`.

The response adds `requested_settings`, `effective_settings`,
`entity_diagnostics`, `l2_diagnostics`, per-recommendation `evidence` with
baseline rank/score and entity/L2 entries, and `timings.entity_ms` /
`timings.l2_ms`. These two run independently of the rest of the pipeline and of
each other, so they must not be summed into `total_ms`. The cache key includes
the feature token (entity version, strength, L2 artifact SHA-256, influence,
shadow mode, GLiNER model/revision), so a flag change never serves a stale
payload.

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

- selects rows whose version differs (or failed, or all with `force`) using
  `FOR UPDATE SKIP LOCKED`, then commits to release locks **before** any remote
  inference;
- reuses stored embeddings and never rebuilds HNSW/GIN;
- updates `entity_extraction_status` per batch, so a pause/cancel leaves the
  job `paused` and simply re-running it resumes from the remaining rows;
- is isolated per dataset (`dataset` parameter);
- reports progress through the normal ingestion job and monitoring records
  (`job_type=live_entity_backfill`).

Other endpoints: `GET /api/db/entities/stats?dataset=...` (coverage,
no_entities, failed, pending), `POST /api/db/entities/backfill/{job_id}/pause`.

## Experimental ranker artifact

`models/experimental_ranker/experimental_ranker.joblib` is imported verbatim
from the research bundle (SHA-256
`8d9a7083b61e64c98e7e3f27c62d642cf2cea825c43fcdc333867ac16e39221a`) together
with its `manifest.json` and `PROVENANCE.md`. It is never retrained here.

- Kind `five_class_xgboost`, 47 features in the artifact's `columns` order,
  classes `same_event, follow_up, useful_background, different_event,
  unrelated`, utility weights `(1, 1, 3/7, 0, 0)`.
- Loading is fail-closed: a column-order mismatch, class-order mismatch or
  feature-count mismatch reports **Not Ready** with the reason, and the live
  baseline is used unchanged.
- Labels are **AI drafts only**, and probabilities are uncalibrated. They are
  not verified editorial judgements.
- Validation NDCG@5 was 0.9326 baseline → 0.9670 selected, but the earlier
  held-out test was 0.8519 → 0.7539 (worse), which is why it ships
  `research_only`, OFF by default, shadow-first.

## Activation, deactivation, rollback

Each switch is independent and reversible:

| Feature | Activate | Deactivate | Rollback |
| --- | --- | --- | --- |
| Extraction | `NEWSREC_LIVE_ENTITY_EXTRACT=1` + restart | set `0` | entities stay stored and readable |
| Entity ranking | `NEWSREC_LIVE_ENTITY_RANK=1` (or per-request `use_entity_ranking`) | set `0` or per-request `false` | no data deleted; results return to baseline |
| L2 ranker | `NEWSREC_L2_ENABLED=1`, then request `use_experimental_ranker` with shadow on | set `0` or per-request `false` | baseline ordering unchanged at influence 0 / shadow |
| Backfill | run the endpoint | pause/cancel the job | re-run resumes; `force=false` never redoes current rows |

A request that explicitly sets a flag to `false` always wins over a deployment
default of ON.

## Limitations

- GLiNER and XGBoost are not loaded on live ranking requests; BGE is only used
  when a text query needs embedding, as before.
- Quantile/percentile features inside the ranker are computed over the bounded
  candidate pool, not the corpus, so values differ slightly from the offline
  research notebook. The substitutions are listed in this document's feature
  section below.
- The artifact was trained on AI-draft labels; treat outputs as a research
  signal until verified editorial labels exist.
- GPU worker throughput depends on the Kaggle runtime; run `/benchmark` after
  startup instead of trusting defaults.

## Feature substitutions vs the research notebook

The ranker uses production live signals where the notebook used offline
proxies. Base features come from the same candidate pool the live path already
loads (`dense_cosine`, BM25 raw/self ratio, word Jaccard, IDF-weighted rare
overlap, story term/identifier/election-year/event overlap, section, day gaps).
Entity features use the persisted GLiNER entities with entity IDF estimated
from the bounded pool. Missing values are filled with 0.0 in the artifact's
exact column order; non-finite numbers are replaced, never propagated.
