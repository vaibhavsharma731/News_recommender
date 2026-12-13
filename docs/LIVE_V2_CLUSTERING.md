# Live V2 event and narrative clustering

**Update, 14 December 2026.** The dedicated [Live V2-C dashboard](LIVE_V2C.md) uses C. The generic V2 CLI still starts with A on a fresh index. Changing the mode replaces the extra postings for that V2 corpus and the dashboard requires a C refresh before it can serve again. The registered Live and Precompute pipelines keep their own data.

**Earlier comparison.** C's validation gain was small and uncertain. V2-D found an additional known follow-up in one database replay, with uneven ranking results. All three optional modes fit the local time budget. A avoids the refresh job and extra postings.

## Research and choices

- [Event-driven news stream clustering](https://aclanthology.org/2021.eacl-main.198/) combines multiple representations and learns the merge decision. [Real-time story identification](https://arxiv.org/abs/2508.08272) distinguishes reports by events, people and places. Our C uses the existing BGE vectors, words, typed GLiNER names and explicit identifiers with inspectable thresholds. A shared name alone cannot join events.
- [Time-aware document embeddings](https://aclanthology.org/2024.lrec-main.1416/) informed the time limits. We use two fixed decays and the existing recurring-news checks. The current labels are too sparse to estimate reliable per-event lifetimes.
- [Hierarchical news clustering at ACL 2025](https://aclanthology.org/2025.acl-long.124/) separates stories, narratives and themes using specially trained Matryoshka representations. D tests two levels with full 384-dimensional vectors. Truncating the current encoder would assume a property we have not established for it.
- [NEWSCOPE](https://aclanthology.org/2025.emnlp-main.1722/) uses sentence-level clustering for complementary news retrieval. D tests a cheap approximation using article terms. This measures overlap and ranking, with no claim about viewpoint diversity.
- We considered [HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html) and temporal graph communities. A density hierarchy or a separate graph would add build and tuning work. The test here prioritizes publication order, a fixed history window and no new services. We did not benchmark those algorithms or reproduce the research models.
- [pgvector HNSW](https://github.com/pgvector/pgvector#filtering) remains independent of cluster membership. A story can match across clusters. A mandatory cluster filter would lose useful background and could limit approximate search coverage.

## Modes and guardrails

| Mode | Offline job | Additional ranking behavior |
| --- | --- | --- |
| A, off | None. Keep normal V2 terms, names and explicit keys | Existing [V2 scoring and vetoes](LIVE_V2_TRIALS.md) |
| B | Semantic control. Join when anchor cosine is at least 0.82 | Shared event adds 0.055 |
| C | Match a report to a specific event within 21 days using words, names, facts, time and cosine | Same event bonus as B |
| D | C events plus a parent story for distinct events. New event roots can join a parent up to 90 days from its first report | Event adds 0.055 or a shared parent alone adds 0.015. Discount repeated coverage by up to 0.08 |

[clustering.py](../live_pipline_v2/clustering.py) reads published articles in timestamp and ID order. It normalizes the stored vectors and considers at most 12 nearest prior reports with cosine at least 0.65 among the last 2,048 publications. One report can nominate a group, but a new member must agree with the group's first article. This limits chain drift. Dense publishing can push a relevant item out of the window earlier than its time limit. Edited anchors and late arrivals can change assignments at the next refresh. The memory cost includes one or two key references per article plus a bounded window of evidence and vectors. The job reads the entire published corpus once per refresh.

C and D check incompatible identifiers and recurring bulletins. Agreement requires at least two shared headline or lead words and either a shared typed name, an explicit event key or at least four matching words. Anchor cosine floors are 0.72 and 0.68 for event and narrative. Add 0.02 per shared name up to two, 0.012 per matching word up to six, 0.04 for a shared explicit key and up to 0.05 time weight with 4 or 30 day half-life. Minimum totals are 0.91 and 0.81 respectively. These are heuristics. A later event member inherits its event's parent.

Only groups containing multiple reports are indexed. Narrative postings require multiple distinct events. The job reconciles versioned keys in the existing postings table in one transaction. [Retrieval](../live_pipline_v2/retrieval.py) adds at most two keys per source and nine raw hits per key. The maximum raw pool is 175 for A, 184 for B/C and 193 for D. [Ranking](../live_pipline_v2/ranking.py) applies the normal rejection rules before any bonus. For D, a selected clustered result can reduce later scores in the same event by 0.08 times the largest Jaccard overlap of headline and lead words. Editorial links are exempt from this penalty. Reasons can include `cluster` and `redundancy_penalty`. Internal group IDs stay out of the API.

## Operation and rollback

Use the separate [V2 runbook](LIVE_PIPLINE_V2.md) and a direct or session-pooled PostgreSQL connection. Python 3.12 or later is required for the clustering command. After ingest or import and activation, choose one mode. This modifies the selected V2 corpus for all V2 readers once the transaction commits.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 cluster --mode c
.\venv\Scripts\python.exe -m live_pipline_v2 status
.\venv\Scripts\python.exe -m live_pipline_v2 recommend ARTICLE_ID
.\venv\Scripts\python.exe -m live_pipline_v2 cluster --mode off
~~~

Use `b` or `d` in place of `c` for those experiments. Status reports posting counts such as `c:e` (event) and `d:n` (narrative). An empty map indicates no active extra postings. No permanent schema migration, inference, notebook change or automatic scheduler is involved. Every refresh takes the existing V2 writer lock. Other operator writes must wait or retry. Readers see the previous committed set until commit. Incoming and changed articles use normal V2 retrieval immediately. An edit removes that article's memberships and a withdrawal cascades its postings. Other members can retain old assignments until the next refresh. Run the same command after a batch, corrections, withdrawals or the release of scheduled articles. Offline testing should use a snapshot for the desired cutoff. Live ANN and current memberships do not provide historical reconstruction.

## Quality evidence

### Fixed lists from the private Level 2 archive

The comparison used 4,593 unique articles with archived features, 2,052 AI-labeled pairs and 391 source lists. We assigned groups chronologically using article text, vectors and extracted entities only. List labels were used for scoring. Direct follow-ups and same-event pairs receive 7, useful background 3 and others 0. nDCG@5 compares ranked gain with the ideal ordering of the full judged list, so omitted positives matter. Only lists with positive ideal gain contribute. The diagnostic split had already been examined in prior work. These are development observations.

| Mode | Grouped articles | Train, 149 positive lists | Validation, 30 | Diagnostic, 11 |
| --- | ---: | ---: | ---: | ---: |
| A | 0 | 0.81474 | 0.80756 | 0.80555 |
| B | 2,335 | 0.81947 | 0.80836 | 0.80408 |
| C | 1,515 | 0.81649 | 0.81106 | 0.80555 |
| D | 2,901 | 0.81754 | 0.80390 | 0.80555 |
| D with the diversity adjustment disabled | 2,901 | 0.81754 | 0.80626 | 0.80555 |

C's validation delta was +0.00350. One list improved, one declined, and 28 stayed level. A paired bootstrap over the 30 lists gave a 95% interval of −0.01660 to +0.02710 using 5,000 resamples and seed 41. This is too uncertain for automatic promotion. B and C both placed 23 of 37 known validation direct pairs in the same event. B also grouped 25 zero-gain pairs. C reduced that to six. D's broader links added 24 zero-gain pairs, six background and two direct pairs on validation. Clustering is too noisy to use as a mandatory filter. The prior archive's dense/BM25 ranking still scored 0.8519 on its diagnostic lists. See [earlier trials](LIVE_V2_TRIALS.md) for the limits of that comparison.

### PostgreSQL retrieval and ranking

Two fresh 4,593-article builds reproduced these top-five counts. Each cell lists **direct / useful background / zero gain / unjudged**. The pool can contain articles outside the labeled lists. An unjudged item can be relevant or irrelevant.

| Mode | 40 validation sources, 37 known direct pairs | 20 diagnostic sources, 17 known direct pairs |
| --- | --- | --- |
| A | 35 / 12 / 22 / 62 | 14 / 2 / 17 / 39 |
| B | 35 / 12 / 22 / 62 | 14 / 2 / 16 / 40 |
| C | 35 / 12 / 22 / 62 | 14 / 2 / 17 / 39 |
| D | 35 / 11 / 21 / 64 | 15 / 2 / 15 / 40 |

Every mode had two empty validation sources and one empty diagnostic source. D's extra direct result is promising, but a single gain with sparse labels cannot establish a consistent benefit. Additional unjudged results prevent interpreting fewer zero-gain items as a measured precision increase.

A separate replay used the existing 445-story Live worker snapshot and the 60-source project pair reference. Every mode returned all 22 known direct matches and 37 background items, with 19 empty lists. Direct MRR@5 was 1.0000 for A/C/D and 0.9556 for B. The counts for same subject but different event, repeated or parallel event and different location combined were 24, 26, 25 and 24 for A through D respectively. There were also 18, 16, 17 and 18 unjudged results and one uncertain result per mode. Rolling back to A reproduced its counts.

## Time and cost

Fresh local PostgreSQL/pgvector fixture with 100,000 synthetic articles. Generation, publication and indexing took 200.5 seconds excluding model inference. With the standalone HTTP server on loopback, each cell used 30 warmups and 500 timed top-five calls. Client counts indicate concurrent callers. The maximum is across both timed runs for that mode. The same deterministic article sample was reused.

| Mode | Extra postings | Offline refresh seconds | HTTP p95 ms, one client | HTTP p95 ms, four clients | HTTP p99 ms, four clients | Max ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | None | 11.61 | 30.49 | 42.91 | 60.06 |
| B | 15,208 | 13.15 | 10.53 | 27.26 | 29.97 | 34.95 |
| C | 99,337 | 17.01 | 11.50 | 24.95 | 28.43 | 31.29 |
| D | 113,937 | 16.75 | 17.91 | 32.99 | 35.01 | 39.79 |

All 4,000 calls succeeded within 500 ms. Each retrieval considered at most 57 distinct candidates in this fixture. Another 500 calls with four clients overlapped a D refresh, with p95 of 46.88 ms and maximum 72.85 ms. The identical refresh changed zero postings. Turning D off removed 113,937 postings in 0.56 seconds. The D query plan used HNSW and the postings index. ANN recall@10 was 0.98 over just ten exact checks.

The first C refresh raised total allocated V2 article and posting storage from 612,360,192 to 631,373,824 bytes. Later switches can retain space for obsolete rows. D originally wrote 199,337 keys. Skipping parents with just one distinct event saved 85,400 postings in this synthetic fixture. Rebuilds reused one database and different preceding modes. Cache warmth and background work varied. Avoid inferring that clustering speeds up searches from small timing differences. Production cost will depend on database size, refresh cadence, cross-host vector transfer and real traffic. No additional GPU call is required. Run the refresh near the database, particularly for cloud deployments.

## Reproduction and release conditions

~~~powershell
.\venv\Scripts\python.exe -m pytest -q tests/test_live_pipline_v2.py
.\venv\Scripts\python.exe -m research.event_entity.v2_cluster_trials PATH_TO_RESEARCH_BUNDLE_ZIP
~~~

Add `--probe` to the archive command for the database comparison. It creates a V2 index in a fresh, disposable local PostgreSQL database. Both `DATABASE_URL` and `DB_TEST_NAME` must identify that same empty loopback database named `newsrec_probe_` followed by 12 lowercase hexadecimal digits. The operator owns its cleanup. Use separate fresh databases for the lifecycle test, the 445-story worker replay and the synthetic scale fixture. The [V2 runbook](LIVE_PIPLINE_V2.md) covers fixture creation. Run `evaluate research/event_entity/pair_reference.csv` on the worker replay between mode changes. For each scale measurement start the standalone V2 server with its route enabled, then run the following command with one and four clients.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 benchmark --loopback-port 8012 --requests 500 --clients 4 --exact-checks 0
~~~

Before promoting clustering, review changed top-five lists on fresh time-separated newsroom examples with independent editors. Include different events sharing people, cities and recurring headlines. Require a reliable gain in direct or useful coverage with acceptable duplicates, empty lists and false matches. Recheck the 500 ms budget from real clients on the target deployment with simultaneous ingestion, pool contention and cold starts. No production latency, traffic cost or editorial quality guarantee follows from the local test.
