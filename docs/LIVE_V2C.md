# Live V2-C

V2-C is a separate article-to-article recommendation dashboard for the English corpus. A build prepares a searchable index and event memberships. Each **Run live** request retrieves candidates and ranks them again from the chosen article. No GPU, remote worker, XGBoost, BM25 or saved recommendation list is needed for that request.

## Create a V2-C database in Settings

Unlock **System Settings → Create a dataset or corpus → Live V2-C · Primary**. Enter a display name and a unique ID of up to 40 lowercase letters, digits or underscores, starting with a letter. Choose **Create database**. The index starts empty and unpublished. Setup requires pgvector and operator access. It starts no notebook.

Each database is a separate schema on the same primary PostgreSQL server. The ID `city_1` uses `live_pipline_v2_city_1`. Requests without a dataset and the V2 CLI target the original `live_pipline_v2` schema, which may be absent. POST `/api/v2c/datasets` registers new databases. GET lists them. Studio selects the first available database if the current selection is absent and sends the dataset ID on reads and builds. Use `?dataset=paired_200k` for the paired archive. Each index has its own articles, postings and state. Builds share a writer lock.

The operator routes `POST /api/v2c/datasets` and `POST /api/v2c/initialize` require `can_initialize` from `GET /api/v2c/status`. Local setup uses a loopback connection to the API and local PostgreSQL with `NEWSREC_V2C_COMPUTE=1` (default). Hosted setup requires `NEWSREC_V2C_ENABLED=1`, `NEWSREC_KAGGLE_JOBS=1` and `NEWSREC_KAGGLE_V2C=1`. Verify the prerequisites in the [deployment guide](../deploy/README.md).

Use **Open Computation** or choose **Live V2-C** in **Computation → Backend processing** for a local build or **Computation → Full Kaggle job** for a hosted build. Select the destination before the CSV. For a full job, stop any inference worker, enable Kaggle power in Settings and run [Check database](../deploy/README.md#check-v2-c-access-before-using-a-gpu) for that destination. Managed direct mode (`NEWSREC_KAGGLE_V2C_DIRECT=1`) gives the job a temporary RDS login scoped to that V2-C schema and a single-IP rule. An optional HTTPS relay publishes through the API. With both disabled, configure the private notebook secret and approved network access. Watch **Monitoring → Pipeline activity** and open the same database in **Live V2-C** after publication.

## First build on the laptop

1. Use the existing project environment with Python 3.12 or later, the BGE tokenizer and PostgreSQL with pgvector. Check that the **primary** database points to localhost. V2-C uses the `live_pipline_v2` schema. It shares this schema with the experimental V2 CLI. Registered Live, Precompute and Reader have separate paths. Use a separate database if you need to keep an A, B or D experiment intact. Back up any existing V2 data before upgrading.
2. Under [Computation → Backend processing → Optional model worker](../deploy/README.md#settings-and-notebook-control), select Live V2-C and click **Start model worker**. Wait for **Kaggle · V2-C · Online**. For manual setup, import [the V2-C Kaggle notebook](../deploy/live_v2c/kaggle_live_v2c.ipynb) into a private GPU session with Internet and the `WORKER_TOKEN` secret enabled. For [V2-C on Colab](../deploy/live_v2c/colab_live_v2c.ipynb), follow the [dashboard connection instructions](../deploy/README.md#run-a-notebook) on a permitted runtime. Use approved article text only. Run the worker and leave it running after warmup. The notebook receives IDs and prepared texts. It needs no database password.
3. In the laptop's private environment or `.env`, set `REMOTE_MODEL_TOKEN` to the matching value and, only for manual setup, `NEWSREC_V2C_WORKER_URL` to the current HTTPS tunnel URL. The token setting is shared with other remote workers. Use the dedicated URL to preserve the existing Live URL. If the dedicated URL is blank, **System settings → Live worker** supplies the shared URL. This changes the worker used by registered Live as well. An ordinary Live worker fails the V2-C version check.
4. Start the API from the repository root, or restart it after changing environment settings. Use the local backend in the browser at [localhost](http://127.0.0.1:5000/).

~~~powershell
.\venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 5000
~~~

5. Open **Computation → Backend processing → Live V2-C** and select a UTF-8 CSV. Start with batch size 128. Reduce it for GPU memory or tunnel timeouts. **Build V2-C** checks the worker, prepares the rows, runs inference, groups events and validates the index. The progress card shows staged changes and final counters. Keep the API and notebook running until completion.
6. Open **Live V2-C** and select the database. Once the index is ready, the notebook can stop. Browse the latest stories or search by whole headline words or exact article ID. Choose an anchor from the list or click **Random**. Check the preview, set the result limit and click **Run live**. Expand **Ranking evidence**, the candidate count or **Request time**. **Use as anchor** previews a result before your next run. Image URLs come from the CSV. A missing or failed image shows section initials.
7. For event grouping alone use **Refresh event groups without GPU** on an existing compatible V2 corpus. This also updates the schema on an older index. Check counts and a sample of known articles before relying on the results.

### Input and repeat runs

Use a header and consistent comma-separated rows with standard CSV quoting. A minimal example with optional fields follows.

~~~csv
articleId,title,postPublishDate,description,body,section,articleUrl,articleFeaturedImage,linked_ids
001,Chennai council approves road repair funding,2025-03-05T10:00:00+05:30,Funding approved by the city council,,City,https://example.org/1,https://example.org/1.jpg,"[""002""]"
002,Chennai council debates road repair funding,2025-03-04T10:00:00+05:30,Council debates the proposal,,City,https://example.org/2,https://example.org/2.jpg,[]
~~~

- Supply unique IDs of up to 100 characters, a nonempty headline up to 2,048 characters and a valid publication date. Use one ISO 8601 format with an explicit offset. The shared cleaner interprets naive times as UTC. Remove future and embargoed rows. Aliases such as `id`, `headline`, `date`, `image` and `url` work. Preserve leading zeros. Provide `linked_ids` explicitly for cross-file references.
- The cleaner matches embedded links and boilerplate in fixed 512-row blocks. Changing file order or block contents can alter derived text. GPU batch size is independently adjustable from 1 to 512. The dashboard caps uploads at 512 MiB. The CSV reader also enforces the Python field limit, typically 131,072 characters per field. Clean oversized article fields upstream.
- Builds add or update rows by ID. A matching input hash skips model inference. Changed metadata can require reprocessing. Omitting an article leaves it indexed. Apply files in revision order and explicitly withdraw takedowns. A session lock excludes competing CLI writers. Managed workers can prepare separate CSVs in parallel. Only one publication transaction can rebuild groups and activate at a time. An old export can still overwrite newer metadata in a later job.
- For large files, run the CLI from the same configured environment. It writes to the selected **primary** database, including a remote one if configured. Verify the destination first. `build-c` runs initialization automatically. For other commands on an older V2 schema run `init` once first.

~~~powershell
.\venv\Scripts\python.exe -m live_pipline_v2 build-c "D:\exports\articles.csv" --batch-size 128
.\venv\Scripts\python.exe -m live_pipline_v2 status
.\venv\Scripts\python.exe -m live_pipline_v2 benchmark --studio --loopback-port 5000 --requests 500 --clients 4 --exact-checks 25
~~~

The generic CLI's `ready` field checks the underlying V2 index. GET `/api/v2c/status` also checks the model recipe and mode C snapshot. After generic `ingest`, `import-live` or `withdraw ARTICLE_ID` changes the corpus, refresh C before serving. Running `cluster --mode off`, B or D also takes the C dashboard offline. The generic read route remains separately opt-in via `NEWSREC_LIVE_V2_ENABLED=1`.

## Evaluate recommendations

Open `/#v2c` directly to keep the other desks' feeds, registry counts and editor inspector out of the first search. Reloading with Live V2-C as the last selected desk also takes this path. The comparison button only needs the names and IDs of Live datasets until you open one. The server reuses year and section counts for the last fully published database in each process. It checks the database and build timestamp on every request and skips reuse if the visible count differs from the published total.

Under **Signals**, leave **Vector search** on. **Use saved similarities** starts on. For a prepared archive this lets even the first click use a saved shortlist. When a shortlist is missing, each API process can reuse up to 41 IDs from a live vector search for each of 512 recent anchors, scoped to the database, dataset and search depth. The query checks the publication timestamp before reuse. Switching **Use saved similarities** off forces HNSW on every run, including repeats. Both modes apply the selected controls and publication cutoff, read current evidence and rank the stories on each request.

**Live V2-C** reads a published database. Choose an article on the left, preview it in the center and adjust the signals on the right. Click **Run live** to show ranked stories below the anchor. Changing the anchor, result limit or signals clears the old ranking. On narrow screens the panels stack and **Signals** jumps to the controls.

System settings shows saved articles per database, including zero before the first import. `GET /api/v2c/datasets?counts=true` uses the published count when available and counts committed article rows when the snapshot is absent. A count alone does not establish that the V2-C index is ready. During a full Kaggle build, processed and staged rows are progress counters. Publication, grouping and checks must finish before new rows become visible. Allow time for these stages when choosing a job limit.

For two CSVs, see [parallel V2-C setup](../deploy/README.md#run-two-v2-c-files-against-one-corpus). Choose the route per worker. Both support managed direct RDS with separate temporary logins and optional 10,000-row checkpoints, or HTTPS through Render with temporary staging. The direct route requires its own writer setup on each worker. Each job commits independently. Both workers share one account’s quota.

Managed direct Kaggle jobs on worker A with `NEWSREC_KAGGLE_V2C_CHECKPOINTS=1` save changes to RDS every 10,000 CSV rows and flush the final partial block. Computation shows confirmed **checkpointed** rows separately. A stopped job can lose unfinished work and any save still in flight. Retry the identical CSV in the same database within seven days. **Reused from RDS** counts matching rows that skipped inference. Grouping and index checks run again before publication. See [managed direct recovery](../deploy/README.md#check-v2-c-access-before-using-a-gpu) for access and cleanup.

1. Choose a publication year or inclusive dates in IST, a section and event group membership. The year fills the available date range and editing either date clears the year selection. Search by all headline words, an ordered headline phrase or exact ID. **Headline or ID** checks both. **Oldest first** reverses chronological paging. **Latest** clears the query and restores newest first, keeping the other filters. **Reset filters** clears the selection criteria. Year and section counts cover the published archive. These criteria select the source only.
2. **Random** selects a published source across all matches, including stories beyond the first page. It skips the current story when possible. **Pick & run** also requests recommendations with the current switches and limit.
3. Try **All signals** and **No groups** on the same article to check how event groups affect the results. **Vector retrieval** and **Headline retrieval** each enable just one retrieval switch. The core score and safety checks still apply. Enable at least one retrieval switch before running.
4. Expand **Ranking evidence** for one card or use **Show evidence** for the whole list. Rate matches **Relevant**, **Partial** or **Off topic**. Click a rating again to clear it. The review bar keeps the source, rated count, request time and next random run available while scrolling. The 500 ms target covers the recommendation request through JSON parsing. Source selection and image loads are separate.
5. Expand **Run history** below the results to see totals for ratings and completed requests within budget. **Review** opens a saved response. **Run again** repeats its source, switches and limit with a fresh timer. Use **Export JSON** to keep the source, results, evidence, settings, ratings by rank, timings and index timestamp. The tab keeps only the last 20 completed runs in memory. Reloading, switching backends or activating a new index clears the history.

### Check why two articles matched

Choose **All signals**, select **Grouped** and **Has event key** and run an article. These filters apply to the anchor only. Keys cover specific cases, exams and selected election or financial periods. Grouping compares reports about an event. Many stories have no explicit key.

Open **Signal details** to check what each switch did. A candidate found by multiple paths counts once in each path. **Boosted** counts displayed stories with a positive contribution. For example, a shared name can affect the score even if that story was found through another path. A link requires stored article IDs. A link back to the anchor can contribute even when the anchor has no outgoing links.

Open **Ranking evidence** on a recommendation. **Found by** lists the matching search paths.

- **GLiNER names** shows the stored name and type pairs the two articles share. Each match adds 0.02 to the score, up to 0.04. Names found in only one article earn no points. **Off** means the signal was disabled for this run.
- **Event key** adds 0.06 for a shared identifier or period, such as an exam and year. **Event group** separately adds 0.055 for membership in the same published event.
- On a **Same event** card, select **Why were these grouped?** to see the first report and how each later article compared with it. Similarity, words, names, event keys and the time gap contribute to the grouping score. Two articles can join through the same first report without matching each other directly.

The extra check runs only on demand. GET `/api/v2c/event-evidence` takes `dataset`, `article_id`, `match_id` and the recommendation's `index_built_at` as `generation`. A 409 means the published pair could not be verified. Run again to get current results. Opened comparisons are included in **Export JSON**. These scores explain the algorithm's decision and do not establish whether the reports actually cover the same event.

## What the controls change

GET `/api/v2c/filters` lists the 150 largest nonempty sections by published article count. GET `/api/v2c/articles` accepts `q`, `section`, `from_day`, `to_day`, `grouped`, `size` and an optional cursor pair `before`, `last_id`. Send `shuffle=true` without a cursor to pick one source. Optionally set `avoid` to the current ID.

GET `/api/v2c/recommend` accepts `article_id`, `top_k` from 1 to 20, the eight Boolean ranking and retrieval signals below and a separate `saved_neighbors` preference. All switches default to on. Signal presets leave the preference unchanged. Reset restores all switches and five results. Changes stay in this tab until reset or reload. They never rewrite vectors or other users' settings.

The dashboard requests `archive_wait=true` when the dataset has at least 100,000 articles or status reports a readable neighbor table. The request can wait up to 20 seconds for a cold index, with an 18-second SQL limit. Ranking, the 500 ms target and the shared concurrency limit stay the same. Omitting this option keeps the 450 ms request and 350 ms SQL limits. The generic V2 API has no archive option.

Omit `archive_ef` for automatic tuning. On the eight-way archive hashed by article ID, PostgreSQL searches eight separate indexes and merges the results. Each index uses depth 24. Other layouts use 64 in archive mode. Both retain the global 41-ID limit. Explicit overrides from 41 through 128 apply only in archive mode. Use `archive_ef=96` to compare the previous setting. Standard requests use 128. The automatic or explicit choice is part of the neighbor cache key. Approximate neighbors can differ.

For a stable archive, run `python -m live_pipline_v2.archive_neighbors --dataset paired_200k` on an operator machine with the intended primary database configured. Choose the published dataset ID. The job reads the embeddings, computes the nearest 41 IDs by exhaustive batched float32 cosine search and verifies the generation, IDs and vector hashes before replacing only that schema's `archive_neighbors` rows in one transaction. Allow for quadratic computation and memory for the vectors and score blocks. Keep this job off the Render web worker. It needs permission to create and populate the table.

On Render, Studio uses a separate read-only pool on the primary database. A disconnected read can retry once within its deadline. The retrieval query checks named dataset registration directly for forced HNSW, preview and other reads that skip the optional table. Archive reads with saved IDs also combine these checks once the server has seen a readable table.

Archive requests with vector search and reuse enabled use saved IDs only when the anchor and publication timestamp match. A missing table or row, missing read access or a different publication falls back to the generation-checked process cache and HNSW. Rerun the command after publication to refresh the shortlists. To compare methods on one anchor, run with `archive_wait=true&saved_neighbors=true`, then repeat with `saved_neighbors=false`. The second request skips both reading and writing the process cache and bypasses the saved table. With `ann=false` both methods are disabled.

**Request time** and run history identify the actual method as **Saved IDs**, **Recent search**, **Live HNSW** or **Vectors off**. These correspond to `vector_source` values `saved`, `cache`, `hnsw` or `off`. The API returns the preference as `saved_neighbors`, the table hit as `archive_neighbors` and the depth as `hnsw_ef` (null unless HNSW ran). History restores the preference. Compare first searches separately from repeats, since a fresh search can still benefit from database pages in memory.

With vector search and at least one other retrieval path enabled, the dashboard waits 600 ms with reuse enabled and a readable neighbor table, or 250 ms otherwise. It can then call GET `/api/v2c/preview` for an archive run. Early matches use the same scoring and checks on candidates found without vector search. Up to five appear while the main request finishes. The final list can change. Only the full response can be reviewed, rated or saved. A recent vector run on the same anchor skips the preview when both runs allow reuse. The timing panel lists early matches separately. The preview uses the shared read pool, a seven-second request deadline and a four-second SQL timeout.

To compare an anchor, choose a V2-C database that has a corresponding Live dataset named `live_<V2-C ID>` by ID. Select a story, then choose **Open same article in Live**. The dashboard checks the ID and headline before opening the Live tab. Run Live there. Both datasets have independent snapshots. Subsequent imports into one do not update the other.

| Switch | Effect when enabled |
| --- | --- |
| Vector search · `ann` | Fetch up to 41 vector neighbors from saved IDs or HNSW, including a possible self hit |
| Headline search · `keywords` | Retrieve by selected terms and two-word phrases |
| Entity matches · `entities` | Retrieve and corroborate typed GLiNER names, add up to 0.04 |
| Event keys · `events` | Retrieve and corroborate explicit clues such as case or exam identifiers, add 0.06 |
| Event groups · `clusters` | Retrieve a shared C event and add 0.055 after evidence checks |
| Editorial links · `links` | Include outgoing linked stories and recognize links in either direction when scoring, add 0.14 |
| Context score · `context` | Add 0.20 times normalized title and lead overlap |
| Freshness score · `freshness` | Add up to 0.01 for newer coverage. The bonus halves for every 365 days behind the newest eligible match. |

### Reading an old article

Choosing 2015 in the picker limits the articles you can open. A recommendation may come from 2014, 2015 or any later year in the selected archive, up to the request cutoff. **Before anchor** and **After anchor** compare publication times. The latest article in the archive can only have earlier or simultaneous matches.

For each enabled headline, name, event or group key, Studio checks up to five entries at or before the anchor, the next four and the two newest later entries. Repeated IDs count once. Early matches and the full ranking use the same date rules. The full list can change when vector search adds candidates.

Reports separated by years need strong supporting evidence. Among eligible matches, a newer article can overcome a relevance gap of at most 0.01. A story with 0.72 relevance still beats a newer one with 0.70. **Ranking evidence** shows the gap from the anchor separately from the age used for freshness. Switching off freshness removes the bonus. Exact score ties still favor the newer article. The separate event grouping step keeps its own date checks.

Cosine similarity and headline overlap always contribute 0.60 and 0.10 times their respective values. Conflict, weak evidence, age and duplicate checks remain active. Supporting terms can still qualify a match with the context weight off. Prebuilt event groups and some keys incorporate names. For a direct name ablation disable entity matches, event keys and groups together. Complete removal of extraction requires a separate offline experiment. Disabling every candidate source yields an empty list. Scores express relative ranking and can exceed one.

Browser time uses [performance.now](https://developer.mozilla.org/en-US/docs/Web/API/Performance/now) from just before fetch through JSON parsing. It excludes painting and image loads. [Server-Timing](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Server-Timing) reports the handler's measured dispatch and checkout, combined retrieval and decoding, ranking and server total. Server total includes transaction cleanup. It overlaps the stages. The remaining browser time includes framework work, transport and parsing. No individual duration is assigned to parallel SQL branches. Compute job timing starts after upload.


## Production review and remaining safeguards

| Failure mode | Protection in this build | Before serving real traffic |
| --- | --- | --- |
| Wrong corpus, unpublished copy or reader permissions | Local access by default, future rows rejected at CSV build, published dates checked on reads, explicit withdrawal | Only load public, approved articles. There is no per-reader entitlement filter. For paywalled, edited or embargoed copy, enforce permissions and sequence updates at the publisher boundary. Test takedowns and a concurrent refresh. |
| Large file, corrupted input or disclosure | [Streaming upload](https://www.starlette.io/requests/), byte cap, temporary file, duplicate ID, shape and date checks, no arbitrary server path in the UI | Use trusted exports and approved photo domains. Browser image requests can contact third parties. Limit request sizes and rates at the gateway, restrict temp storage and monitor disk usage. See [upload controls](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html). |
| Model drift, reordered vectors, GPU outage | Pinned [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) and [GLiNER](https://huggingface.co/urchade/gliner_small-v2.1) revisions, token required, warmup, authenticated probe, health contract, tokenizer check, ordered batch IDs and finite 384-dimensional vectors. Existing C snapshot survives inference failure. | Freeze a tested GPU environment and compare outputs on difficult names. Monitor extraction coverage, truncation, device and throughput. Try smaller batches on memory errors. [Quick tunnels](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/) are for development. Use a managed private worker and an approved data agreement at scale. |
| Concurrent writers, stale groups or partial publication | Exclusive CLI or shared Kaggle session lock, disjoint ID reservations for concurrent uploads to the same destination, transaction advisory lock before publication, no open publication transaction during inference, temporary spool, one transaction for all changed rows, postings, grouping, index checks and activation. Reads use [one statement snapshot](https://www.postgresql.org/docs/current/transaction-iso.html). | Use a direct connection or session pooling with room for a lock holder, build and readers. Budget staging space, WAL, locks and replica lag. Initial [index creation](https://www.postgresql.org/docs/current/sql-createindex.html) can block writes. Migrate in staging and measure peak refresh duration. |
| Interrupted dashboard job | One background build per API process, status polling, rollback on transaction failure, reuse of committed rows | This is an in-memory job on a single laptop process. A restart loses status. Repeat the same export and batch size to reuse matching inference checkpoints on the same disk. See [notebook controls and recovery](../deploy/README.md#job-controls-and-recovery). Use the CLI under a durable scheduler with retries, checkpoints and alerting for unattended work. See [FastAPI's background work guidance](https://fastapi.tiangolo.com/tutorial/background-tasks/). |
| ANN misses, broad query or hot database | HNSW cosine with search breadth 128 (automatic 24 or 64 in archive mode), bounded postings, GIN [headline lookup](https://www.postgresql.org/docs/current/textsearch-indexes.html), keyset pagination, eight shared read slots per process, 350 ms statement timeout and 450 ms recommendation budget for standard requests. Archive requests use the longer deadlines above. Status, filters and article browsing allow seven seconds for multiple database round trips. Timed-out tasks retain capacity until exit. | Track 503s, queueing, [pool saturation](https://docs.sqlalchemy.org/en/20/core/pooling.html), CPU and p95/p99 including network. Check query plans and exact nearest neighbors. [Filtered approximate search](https://github.com/pgvector/pgvector#filtering) can lose valid results. Benchmark any new eligibility filters. Never count timeouts as quick successes. |
| Wrong event, sparse evidence or repetition | C compares against event anchors, using up to 2,048 earlier stories, 12 nearest candidates and a 21-day event limit. It requires text evidence and checks conflicts. Every recommended pair is checked separately. Empty results are allowed. | High-volume days shorten the effective window. Audit wrong locations, rolling deadlines, aliases, follow-ups, duplicates and empty sources by section. Review time-separated newsroom judgments against registered Live and A at matched coverage. The [earlier C improvement](LIVE_V2_CLUSTERING.md) was small and uncertain. |

### Operation and rollback

The dashboard ships with the Render frontend. When the status route returns 404, the dashboard shows the backend as unavailable. It hides the upload, worker settings and event refresh controls until the backend confirms local build access. A code deployment does not transfer the laptop database. For online recommendations, restore and verify the V2 schema in the target database before enabling reads.

The laptop API exposes GET status, filters, articles, preview, recommend and event-evidence under `/api/v2c` by default to loopback. `NEWSREC_V2C_ENABLED=0` disables the routes. Render defaults to disabled. Setting it to `1` allows external reads, so put authentication, traffic limits and appropriate database permissions in place first. A 404 can mean disabled route or missing article. A 503 can mean index unavailable, exhausted slots or time budget exceeded. Inspect status before retrying.

POST `/api/v2c/compute` takes a raw `text/csv` body, a `batch_size`, and header `X-NewsRec-Compute: v2c`. Use `refresh_only=true` for a rebuild without a file. The job requires loopback peer, host and database, a matching Origin when supplied, and a non-Render process. Set `NEWSREC_V2C_COMPUTE=0` on any shared or proxied deployment. The local checks assume a trusted laptop. Never forward this write path from a public proxy.

Back up the schema and rehearse restore on a compatible PostgreSQL and pgvector pair. See the [staging restore procedure](LIVE_PIPLINE_V2.md). Compare counts, recipe, grants, indexed query plans and a fixed recommendation sample before switching traffic. On rollback disable the V2-C routes and keep using the registered pipelines. To reverse a **committed** corpus change restore the prior snapshot in a clean staging database. An in-flight rollback cannot undo an already committed update.

## Local checks on 14 December 2026

- A three-story CPU smoke test used the notebook inference code, cached model snapshots and a local HTTP worker in place of Kaggle's tunnel. Unauthenticated embedding failed. Two related articles formed an event. The unrelated story was excluded. Changing batch size reused all three rows. A DeBERTa tokenizer regex warning appeared in both Transformers 4.57.6 and 5.19.0. The two versions produced identical token ID sequences over 445 archived title and description pairs. Check against the Kaggle image before a full build.
- On 445 archived articles, C grouped 77 stories into 30 events. The top five included all 22 known direct pairs across the 15 sources with direct labels. Of 60 evaluated sources, 19 returned nothing. Other returned labels included 8 same-subject different-event, 13 repeated or parallel events, 4 different locations, 37 background, 17 unjudged and 1 uncertain. These sparse development labels cannot establish production precision.
- Chrome on a disposable database exercised source search, zero hits, empty recommendations, toggles, reset, evidence, timing, re-selection of Reader, Compute, event refresh and a 390 px viewport. The archived rows lacked photos. A separate intercepted response verified loading and fallback for broken images.
- Run `tests/test_live_pipline_v2.py` and `tests/test_v2c_studio.py` against an isolated test database. Integration tests require `DB_TEST_NAME` matching the primary loopback database name `newsrec_probe_` followed by 12 lowercase hex characters. For the scale test use a **fresh** such database, set `NEWSREC_TEST_V2C_SCALE=1` and run `python -m pytest -s tests/test_v2c_scale.py`. This opt-in test leaves the synthetic fixture in that disposable database. It checks that the real recipe rejects it before using a test-only recipe override. The test runner used here removed its databases afterwards.


### 100,000-article capacity trial

The opt-in test served the V2-C FastAPI router alone through Uvicorn on loopback with warm PostgreSQL and persistent HTTP connections. It sampled the same 500 source IDs for each client count. It timed top-five requests through JSON decoding. Both runs produced nonempty results with zero errors.

| Concurrent clients | Requests under 500 ms | p50 | p95 | p99 | Maximum | Requests/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 500/500 | 10.20 ms | 11.32 ms | 12.19 ms | 14.68 ms | 96.78 |
| 4 | 500/500 | 24.96 ms | 30.86 ms | 33.61 ms | 36.44 ms | 158.67 |

The synthetic build took 247.39 seconds and the C refresh took 14.27 seconds. Reported storage was about 613 MiB including 195 MiB for HNSW. The sampled plan used HNSW and the posting index. Raw ANN recall@10 was 97.6% across 25 comparisons with exact neighbors. The most candidates considered was 56. ANN recall measures vector search only.

Synthetic articles use generated vectors and names and have no explicit event keys. These timings exclude real model work, browser rendering, image downloads, wide-area traffic and production contention. Test again with representative published articles, a cold cache, peak concurrency, ongoing ingestion, the deployed gateway and editorial labels. Track the percentage of all attempts that return useful recommendations within 500 ms alongside errors and empty results.
