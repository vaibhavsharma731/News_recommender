# Event ranking readiness

## Storage and availability

Both isolated schemas use the same `articles` definition (`db/models.py:Article`; `db/dataset_repository.py:DatasetRepository.create_dataset`).

| Columns | PostgreSQL type |
|---|---|
| id (primary key), section, subsection | varchar(100) |
| title (required), description, body, url, image, linked_ids, story_terms_text, text_embed, text_bm25, text_rerank | text; linked_ids encodes a JSON list |
| story_identifiers, story_terms, story_events, story_election_years | text[] |
| date | timestamp with time zone |
| created_at, updated_at | timestamp without time zone |
| is_live, premium, is_truncated | boolean |
| page_views, unique_users, embed_token_count, rerank_token_count | integer |
| recipe_version | varchar(32) |
| embedding | vector(384) |

Cached schemas own ranked pairs and a directional shortlist cache. Live schemas own the cosine HNSW, full-text and identifier GIN indexes, compact article_story_search and bidirectional article_links. Both own ingestion_jobs. The optional live BM25 document, document-frequency and corpus tables are per schema. The registry and execution history are shared within each physical database.

Previous deployment verification counted 50,000 live rows on RDS and zero cached rows in the new Supabase dataset. The local evaluation took the 320 newest embedded articles from the local Render-demo copy. All 320 had descriptions, bodies, positive views and story terms. Eleven had election years and zero had extracted case identifiers. Real identifier recall cannot be inferred from this slice. PostgreSQL 18.6 and pgvector 0.8.7 were available locally. The local Torch runtime had no CUDA device.

## Preprocessing and inputs

`src/data_loader.py:clean_dataframe` resolves CSV aliases, deduplicates article IDs using latest publication date and input order, cleans text, and extracts “Also Read” links. `clean_dataframe_live` reuses cleaning and omits the cross-encoder representation. `compose_sentence_budgeted_text` prioritizes headline, description, then opening body sentences. The BGE-small-en-v1.5 embedder uses the same 256-token maximum in both profiles, and ingestion requests normalized vectors. `src/reranker.py:build_reranker_pairs` and `Reranker.score_pairs` budget article pairs symmetrically. V1 allows 512 total tokens, V2 256 with 126 content tokens per side plus four reserved tokens. Search has its own query-first policy.

`src/story_signals.py:extract_story_signals` normalizes Unicode (NFKC), case, dashes and whitespace. The two identifier patterns recognize case/FIR/appeal/petition/complaint/suit/writ references with a slash-year suffix or an explicit number marker. Values lose spaces and hyphens. Extraction reads title, description and the first 1,200 body characters. Capitalized lead phrases supply up to six phrases, and lead frequency/length supplies up to twelve keywords. Existing word sets supply event groups; years are emitted only for election vocabulary. These are heuristics. The live ingestion/backfill path populates the stored signals; cached columns can be empty.

`focused_story_query` combines phrase anchors with bounded context or pairs of context terms. The SQL identifier branch uses array overlap and exact intersection size. `classify_story_match` first rejects disjoint nonempty identifiers or election years. A shared identifier qualifies at strength 1; an editorial link with term overlap or cosine ≥0.52 qualifies at .94. A related feature requires compatible years, no source case identifier, cosine ≥.80 and at least two independent shared headline/summary signals. Words forming a person’s name can count as one signal. Broader-topic admission can fill a shortage for ordinary sources at cosine ≥.72 with term overlap.

## Actual scoring order

- **Cached.** `db/pipeline.py:_focused_query` uses headline tokens plus 15 high-IDF description/body terms. `src/retrieval.py:BM25Index` uses per-field frequencies, lengths, averages and document frequency. Effective TF sums normalized field TFs weighted 3/1.5/1 for headline/summary/body; all field length factors are .75. Term saturation uses k1=1.5 and IDF is ln(1+(N−df+.5)/(df+.5)). The top 50 lexical and dense candidates enter quota selection with RRF contributions w/(60+rank). V1 keeps 20, experimental V2 up to 40. V2 suppresses canonical URL and identical headline/long-summary copies in the result set. Embeddings and full articles are preserved.
- **Cached final ranking.** `_rank_and_build` blends .55 cross-encoder probability, .15 BM25 divided by the source self-score (clipped), and .30 cosine percentile from the fixed background table. Ranking applies relevance × domain multiplier + signal agreement adjustment. `src/scoring.py:boost_parts` uses outgoing editorial link ×1.40, matching focused section/subsection ×1.10/1.05, umbrella ×1.02/1.02, logarithmic popularity up to ×1.015 and recency up to ×1.04 using section half-lives. `signal_agreement_adjustment` uses lexical/dense rank tiers (5,15,25), CE thresholds (.55,.35) and mismatch rules. `mmr` greedily selects up to ten using .91 × score − .09 × maximum selected-item cosine above .76. Calibration uses unboosted relevance. The bounded large-corpus reverse pass can omit global branch rank evidence.
- **Live.** `db/repository.py:retrieve_live_story_candidates` merges dense, compact GIN, identifier and editorial-link branches, each capped at 50. Link/identifier hits have priority, then RRF and ID; at most 80 rows are hydrated. Equal branch weights and k=60 are the baseline. V2 can reorder the lexical branch by candidate BM25; its raw score is recorded separately. Final lexical input stays PostgreSQL cover-density rank. Filtered dense retrieval probes up to 12,001 rows; small pools use exact cosine and broad pools use iterative relaxed HNSW with exact reordering of scan results. Index operator is vector_cosine_ops with <=>.
- **Live final ranking.** `api/server.py:_compute_live_article_recommendations` filters future rows and evaluates eligibility first. Direct base = .70 + .16 × strength + .07 × nonnegative cosine + .04 × clipped lexical. Related-feature base = .30 + .65 × cosine + .05 × clipped lexical. Broader base = .20 + .25 × cosine. Shared boosts apply to base, with freshness measured against newest eligible date using 730-day half-life. Optional MMR selects the set and presentation puts broader results last. Display calibration uses capped relevance and up to two branch signals. Optional section reading has its own response field.
- **Confidence.** `src/calibration.py:ConfidenceCalibrator` uses sigmoid(4.85 × clipped relevance − 2.60 + .35 × max(agreement−1,0)), clipped to [.01,.99]. New-model probability calibration has not been validated on graded judgments.

## Timing and insertion points

Cached execution history records parse, clean, storage, embedding, index, forward ranking, reverse duration, reused/scored pairs and peak memory. Live timings separate source lookup/preparation, dense, lexical, identifiers, links, candidate loading, eligibility, scoring, enabled boosts, MMR, calibration and response building. Measured durations, counts and sample limitations are in [the V2 report](recommendation_v2_report.md).

Future work could derive additional metadata during cleaning or via a resumable backfill, then test an indexed lookup in the existing bounded SQL retrieval. Qualification and evidence already have insertion points in `classify_story_match` and `_compute_live_article_recommendations`. Cached scoring could consume the same persisted metadata in `_rank_and_build`. Article-to-article serving can continue to use stored vectors throughout.

## Actual results for manual review

Top returned V2 candidate on the local sample. These examples have no editorial grade.

| Source article | Recommended article | Current qualification | Review question |
|---|---|---|---|
| 3313533 · Ambani family properties | 3581144 · richest families and net worth | broader_topic | Does family identity help a property reader when the subject changes to net worth? |
| 3443152 · expensive gifts exchanged by billionaires | 3584298 · Ambani family salaries | broader_topic | Is the relationship specific enough for related reading? |
| 3118698 · Jimmy Naval Tata’s living arrangements | 3452248 · Tata family history | broader_topic | Useful biography background or a weak subject match? |
| 3582209 · Raksha Bandhan date, history and significance | 3582232 · Raksha Bandhan wishes to send | related_feature | Does the occasion outweigh the change in reader intent? |
