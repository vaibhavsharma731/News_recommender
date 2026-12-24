# Runtime observations and evidence

## 23 December 2026 - Workbench search and latency

Before deployment, Render returned 409 for Union Budget on PRECOMPUTE_1 with tfidf and 10 hits from the Live response cache. Fresh Live Hybrid 1401896 took 14639.85 ms server-side, including 10425.36 dense and 603.78 merge/load. V2-C paired_200k 1139893 used saved neighbors and took 1326 to 2995 ms server-side across four reads.

Local edits only. A disposable PostgreSQL fixture returned ten cached Union Budget hits without models. For 10000 synthetic rows, 30 alternating warm samples per version after two warmups gave median saved V2-C retrieval plus ranking of 16.68 to 11.91 ms (eight hash partitions) and Live candidate retrieval of 23.69 to 22.23 ms (100 lexical matches). A separate 20-sample all-match Live trial went from 155.71 to 160.28 ms. Returned V2-C results and Live candidate order matched the original for each comparison. These are local function timings. Hosted performance after deployment and the browser target remain unverified.

## 23 December 2026 - Live V2-C Design and Anchor pool

Render deployed `f32c7e7` as `dep-dclnitafngtc73d65cc0`. In Chrome at 1440 by 950, Design had a five-second pulse and 37 boxes. Playback highlighted a step. Anchor pool returned 40 stories from `paired_200k`. Selecting one and reopening Design showed the starting article. Separate requests for 1139893 returned five results each with saved IDs and forced HNSW at depth 24 before this release.

## 22 December 2026 - Live V2-C saved similarities and HNSW

Render deployed `d24db92` as `dep-dckn70k0916s73etke7g` at 00:16 IST. In Edge, opening `/#v2c` and restoring V2-C on reload made no full dataset, editor article or database inspector requests. For `1139893`, the dashboard reported 882 ms with saved IDs. Forced HNSW showed early matches at 671 ms, finished at 4,128 ms and took 1,150 and 386 ms on repeats. The first three positions agreed and the two methods shared four of five results. Starting from Overview with `618461`, the dashboard reported 812 ms with saved IDs and 3,294 ms with HNSW. Both runs produced one result. Filter and full recommendation requests succeeded. The dashboard cancelled outstanding previews when full results arrived. These are individual observations including network time.

The deployed browser checks also covered history review and rerun, reset, disabling vector search, 390 and 1,440 pixel layouts and switching to Editor, Search, Reader, Live, Overview and back to V2-C. The paired Live comparison opened article 203764 in live_paired_200k with the matching headline.

In Edge with `13f437a`, opening V2-C immediately from Overview overlapped multiple full dataset scans, article pages and the editor inspector with V2-C's filters and searches. The first forced HNSW request for `73949` took 11.1 seconds. Another browser run for `34651` took 12.8 seconds with saved IDs and 12.3 seconds with forced HNSW. Optional previews and a filter request returned 503, while both full recommendation requests completed. With unrelated requests paused for the same anchor and V2-C filters enabled, the two times were 586 and 669 ms. This included a possible warm database effect.

The laptop ran 76 Python checks for V2, Studio and frontend layout, two separate dataset isolation and registry checks, and 14 Node tests. The registry tests used a second disposable PostgreSQL database with pgvector. Studio tests cover changing generations, a partially visible catalog, saved ID reuse, forced search, publication and hosted registry checks. The invalid-input case produced the existing date parsing warning.

Render release `13f437a` went live as `dep-dckn0r0u01pc73fjqe60` at 00:03 IST. The `paired_200k` RDS snapshot remained ready. The automatic setting returned `hnsw_ef=24` when forced live. A sequential test alternated methods across 30 random articles (seed 7676321) using the same API client, all signals, five results and `archive_wait=true`. The previous and automatic depths both used `saved_neighbors=false`. Each row covers the first request for ten different articles during this test. The database page cache was left alone.

| Method | Median server | Median client | Client range |
| --- | ---: | ---: | ---: |
| HNSW depth 96 | 5,767 ms | 5,911 ms | 4,419 to 8,679 ms |
| Automatic HNSW depth 24 | 2,283 ms | 2,399 ms | 1,838 to 4,216 ms |
| Saved IDs | 510 ms | 645 ms | 485 to 1,635 ms |

Median server ranking took under 3 ms for each method. The server spent most of its time retrieving and decoding data. Only one of the 30 first requests finished within 500 ms on the client. Rechecking the ten automatic HNSW anchors with saved IDs and comparing both modes on `73949`, `34651` and `49704` yielded 13 identical ordered lists (60 results, one empty list). All 46 requests succeeded. For `34651`, results included November 2014, January 2015 and April 2018. This snapshot ends on 3 December 2018 IST.

On 21 December, Render release `d2cb4b8` added **Use saved similarities** and the actual source in results and timings. The deployed `paired_200k` dataset was ready with 200,000 articles and a readable neighbor table. The first 18 articles used all six request orders across saved IDs and forced HNSW depths 64 and 96. The final ordered lists agreed on all 18, including three empty lists. March 2015 article `49704` returned matches from November 2014 through November 2018. A separate run added 36 unseen articles. Taking only the first request for each of the 54 distinct articles, median client times were 825 ms for saved IDs, 5,465 ms for depth 64 and 6,062 ms for 96 (18 different articles per mode). A saved-only sequence of 12 other articles had a 567 ms median. At peak during the first comparison, CloudWatch recorded about 888 RDS reads per second averaged over a minute. One Edge run with forced depth 64 took 17.6 seconds.

The laptop comparison used 300 anchors sampled with seed 321060 and exact cosine shortlists on the matching 200,000 vectors. With a temporary eight-way PostgreSQL hash partition by article ID, median vector lookup fell from 113.0 ms at depth 96 to 43.0 ms at depth 24. At 24, recall of the exact nearest 40 was 96.6%. After full ranking, 289 of 300 ordered lists matched exactly and 1,178 of 1,190 reference IDs appeared for their respective anchors. At 96 the corresponding counts were 298 lists and 1,188 IDs. These measure agreement with exhaustive retrieval. Editorial relevance needs separate judgments.

On the laptop single-index table, depth 64 took a median 1.92 ms with 95.9% recall of the nearest 40, versus 2.33 ms and 97.4% at 96. Temporary IVFFlat with 200 lists and 15 probes took 47.6 ms with 95.4% recall. These vector-only timings include the local SQL call. No IVFFlat index or new partitions were created on RDS.

## 21 December 2026 - Old-article coverage on live V2-C

Render deploy `5a9e64f` went live as `dep-dckl1mcs728c73bofqkg`. RDS status for `paired_200k` remained ready at 200,000 articles with the saved neighbor table readable. This snapshot ends on 3 December 2018 IST, so stories published later are not available until they are added to the dataset.

For the May 2015 anchor `73949`, the all-signals request returned the same five IDs before and after the release and reported `archive_neighbors=true`. Three post-release warm server times were 271, 132 and 131 ms (median 132 ms); browser elapsed times were 526, 295 and 391 ms. Before and after this change, the warm server time was about 130 ms, so the added date lookup kept the fast path.

With vector search off and headline retrieval on, anchors `34651` and `49704` returned accepted stories published both before and after each anchor. The `49704` results reached from 2014 through December 2018. This exercised date coverage from indexed postings without vector candidates. Local regression tests also passed for a 2015 anchor with a relevant 2014 story and 2025 update, plus a historical request cutoff.

## 21 December 2026 - Faster Live V2-C archive recommendations on Render

Before the date coverage release, Render served e28a4b9 for the published RDS dataset paired_200k (200,000 articles). The offline build verified all article IDs and embedding hashes before installing about 124 MiB of per-article neighbor IDs. Live reads validate the registered dataset and fetch its saved IDs in one query; a missing or stale table entry falls back to HNSW.

With the same seven article IDs and options, all five result IDs stayed identical and in the same order. Median end-to-end laptop request time was 5.227 s on 8c533b7, 0.564 s on 323b283, and 0.437 s on e28a4b9. On the deployed version the seven requests ranged from 0.366 to 0.645 s. A second warm request took 0.229 s. A separate 16-anchor check had a 0.477 s median (0.355-0.560 s); one valid anchor had no eligible results.

The first ten different anchors in a fresh browser sequence ranged from 0.407 to 8.006 s of server time; the first four took 3.44-8.01 s as the database cache filled while the page was making other startup requests. CloudWatch showed a temporary read-I/O increase and Render CPU was low. Warm requests were much faster, but first-click latency remains variable and is not guaranteed below 500 ms.


## 17 December 2026 — Separate Precompute and Search tabs

Local Chrome tests used the same sample API responses with the previous and updated dashboard at widths of 320, 390 and 1440 pixels. The sampled controls on both pages retained their dimensions and horizontal positions. Checks covered the four article tabs, separate dataset selections, a search query, a random story opened in Precompute, page reloads and the Overview shortcut. These checks used local frontend files.

## 17 December 2026 — V2-C archive dates and removal of the empty default

On Render at `2c9a33b`, the `paired_200k` archive spanned July 2004 through 3 December 2018 IST. Four selected 2015 anchors (`34651`, `49704`, `72890` and `73949`) returned 17 later stories in 20 positions. The newest article, `1401904`, had no later matches. The picker starts with recent articles. No ranking rule can supply coverage beyond the end of the loaded archive.

On RDS, the original `v2c` schema was unpublished with zero articles and zero postings. Only that schema and its empty index and unpublished state were dropped. The separate `paired_200k` schema had 200,000 articles and the same ready snapshot before and after. The temporary network rule was revoked. Render's dataset list then showed just `paired_200k`. A new run for May 2015 article `73949` returned five later stories, led by March 2018 article `1098052`.

On the laptop, a repeatable sample of 300 anchors from 2015 in the matching `v2c_local` snapshot used the first IDs ordered by `md5('ie-date-test-' || id)`. With all signals on and five results requested, 252 anchors returned results in each run. The local retrieval and freshness changes raised the number with later coverage from 224 to 231 and the number with a later first result from 140 to 158. Results at least 365 days later increased from 243 to 346. These counts measure dates. They do not establish editorial quality or hosted latency.

The isolated PostgreSQL suites for V2 and Studio passed 68 tests, including a 2015 anchor, a relevant 2025 update, a conflicting case and a historical cutoff. The Overview, GPU and monitoring JavaScript suites passed 14 tests. Local Chrome replays at 390 and 900 pixels checked before and after labels, preview replacement and freshness evidence against laptop responses. The ranking and dashboard changes were local at this check.

Local cleanup removed generated bytecode, obsolete test and probe folders, an unused package download cache and 43 repeated CSV uploads verified by content hash and original filename. The latest copy in each duplicate set was retained. The file catalog excludes temporary pytest work directories.

## 17 December 2026 — Render archive speed and signal checks

Render marked `2c9a33b` live at 01:58 IST. Seven hosted dashboard files matched the checkout after newline normalization. In **Live V2-C** the published `paired_200k` index reported 200,000 articles, 84,676 grouped articles and 28,346 groups. The default `v2c` database was unready.

From the laptop, seven pairs of HTTPS requests used **All signals** and top five. The preview started 250 ms after the full request, as in the dashboard. Durations include transfer and JSON decoding from the start of the full request. Rendering and image loads are excluded. Cache state varied. The medians were 1.311 s to early matches and 4.726 s to final results. Server ranking took 2–5 ms. A repeat of `1394485` returned identical results in 0.691 s. Cold vector retrieval can still take several seconds.

| Source ID | Early (s) | Final (s) | GLiNER boosts | Event key boosts | Group boosts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1394485 | 1.311 | 3.731 | 5 | 3 | 3 |
| 1401896 | 0.856 | 6.464 | 5 | 0 | 1 |
| 1401932 | 1.021 | 7.435 | 5 | 0 | 0 |
| 1401944 | 1.447 | 4.726 | 5 | 0 | 0 |
| 1401942 | 1.206 | 10.340 | 5 | 0 | 3 |
| 1401904 | 4.033 | 4.595 | 5 | 0 | 2 |
| 1396286 | 2.430 | 2.928 | 5 | 4 | 2 |

For all 35 final stories the weights summed to the score within rounding. Shared typed names and event keys matched the stored intersections. **Grouped** and **Has event key** worked together. On `1394485` each switch was disabled in turn and each of the six retrieval paths was run alone. Vector search found 40 candidates, headlines 31, names 19, keys 15, groups 3 and outgoing links 0. Context and freshness boosted all five displayed stories. Turning off either event signal changed the top five. None of the seven sources had outgoing links. The +0.14 link boost was verified only in a disposable database using a CSV with `linked_ids`.

To reproduce a match, search by **Exact article ID** for `1394485`, run **All signals** and open **Ranking evidence** on `1396278`. GLiNER matched BJP and Congress as political parties (+0.040). The Congress 2018 election key added 0.060 and the shared group added 0.055. **Why were these grouped?** showed both comparisons to the first report `1394082` at 0.959064 and 0.925858 against 0.91. An offline 390 px Chrome replay with the hosted recommendation, preview and proof responses verified preview replacement, final ratings, signal counts, evidence expansion and width. Live checks used HTTPS because the in-app browser was unavailable.

## 17 December 2026 — Archive performance and evidence checks before release

On Render at `8f1eb26`, the paired 200k run for `1394485` took 9.887 s on the server and 0.695 s with vector search disabled. Event keys and group membership both changed the top five when disabled separately. Other initial full requests ranged from 6.046 to 11.304 s including transfer. These spot checks depend on database cache state.

The laptop paired 200k snapshot contained 199,085 articles with stored typed names, 2,931 with explicit keys, 84,676 grouped articles and no stored editorial links. On 500 sampled anchors and two chosen examples, switching HNSW breadth from 128 to 96 changed three of 1,915 top-five entries and no first results. This comparison measures agreement with the previous approximate search. On a disposable database 22 Studio and 44 V2 tests passed, including a linked pair, all switches and the preview. Fourteen Node checks and a 390 px offline evidence fixture passed.

## 17 December 2026 — Live and V2-C evidence on Render

GitHub accepted `1299ba3` on `feature/newsrec-trays-worker`. Render had automatic deployment disabled. Monitoring showed idle pipelines before the manual deployment. Render marked the revision live at 01:36 IST. The hosted HTML, V2-C and pipeline guide scripts and styles, Overview script and editor script matched the checkout after newline normalization.

- In `live_paired_200k`, a fresh Live request for article `1401904` explicitly asked for entity ranking. It returned five recommendations, disabled status, strength 0 and zero entity adjustments. The Live path excludes the experimental XGBoost reranker.
- With **All signals** in **Live V2-C → Paired archive · 200k**, article `1401904` returned `1400430` first. They shared five typed names for +0.040 and the published event group for +0.055. The separate event key contributed zero. **Why were these grouped?** identified `1400430` as the first report. The comparison scored 0.988417 against a 0.91 threshold. With the three switches off, the results carried no shared names, group boost or matching event keys.
- On that anchor the first server request after deployment took 10.26 seconds. Three repeats took 1.60, 1.08 and 1.15 seconds on the server and 2.20, 1.18 and 1.26 seconds over HTTPS from the laptop. Ranking took under 5 ms each time. The 500 ms request target remained unmet. These observations include different cache states and do not isolate the effect of neighbor reuse.

## 17 December 2026 — V2-C evidence checks on the laptop

In disposable PostgreSQL databases, 21 Studio tests and 44 generic V2 tests passed. The new cases check stored GLiNER matches, group members linked through a third report, stale generations and missing records. At this check GitHub and Render still pointed to `5ec8683` on `feature/newsrec-trays-worker`.

All 36 Live process and entity regression tests passed with the offline research artifact included in the test copy. In headless Chrome a synthetic recommendation showed the off, no-match and matching states. Only the group button fetched comparisons. The desktop card and a 390-pixel frame both passed the interaction and width checks.

The targeted checks also passed 5 upload, preprocessing and cache tests, 29 Live story and search tests and 14 JavaScript tests. That brings the total to 135 Python and 14 JavaScript tests.

## 17 December 2026 — Live import checks on the laptop

- Local CPU tests covered CSV upload and Live preprocessing in disposable PostgreSQL databases. New imports leave extraction status empty. Changing the input of a historical extraction clears those records without scheduling another job. The stored text comparison is limited to articles with archived metadata.

## 16 December 2026 — local Live, Overview and V2-C changes

- Before this change, a Render article request for `1401904` in `live_paired_200k` reported 59 adjustments using stored entities. XGBoost had already been retired. The local checkout skipped extraction and entity ranking on Live. Local regression tests covered legacy overrides, the disabled backfill route and worker separation. Deployment and post-change verification were pending at this check.
- In headless Chrome with stubbed data, checked automatic step progression on desktop, pause, single steps, detail view, switching maps and returning to the full map. At 375 pixels wide the active step stayed below the controls. The walkthrough has its own timer and never starts a recommendation job.
- On the laptop's 200,000-article `v2c_local` database, 48 paired warm retrieval and ranking measurements across 12 anchors gave median 8.32 ms before and 7.42 ms with neighbor reuse. Ranked results and candidate counts matched in the sample, including separate cutoff and vector-disabled checks. The timings exclude network and browser work. Missing neighbors and changed snapshots require a fresh vector search.

## Render anchor filters and paired RDS archives, 16 December 2026

Render marked `d4608d2` live at 15:53 IST on `News_recommender` from `feature/newsrec-trays-worker`. Monitoring showed no running imports before the deployment. The hosted HTML, V2-C and archive picker scripts and V2-C stylesheet matched Git. The default V2-C dataset was empty. Choose **Paired archive · 200k** in **Live V2-C**. Its ID is `paired_200k`. The separate Live copy uses `live_paired_200k`. Use **Open same article in Live** after choosing a V2-C anchor. Later uploads and event refreshes in one dataset do not update the other.

The laptop V2-C snapshot covered 200,000 unique articles from 11 July 2004 through 3 December 2018 IST. RDS reported mode C, 2,242,520 postings, 84,676 grouped articles and 28,346 events. The 15 year buckets summed to 200,000 articles. Both copies use eight hash partitions by article ID with a vector index on each partition. This let each index build fit the existing instance's memory budget. The source supplied no editorial links.

The normal Live import checked the model input hash against the laptop V2-C snapshot for every article, reused the original vectors and cached GLiNER results, and rebuilt the Live story signals and search indexes. No GPU inference ran. The operation left the existing Live and V2-C datasets in place.

RDS validation matched all 200,000 IDs, vectors, titles, publication times, sections and URLs. Both sets of vector indexes were valid. Render reported 2,082,611 Live entity records across 199,937 articles, 63 with no entities and zero pending or failed. The new Live snapshot has no CSV upload job. Its article count appears in the dataset list. The prior `LIVE_2` still had 5,001 articles. At validation the paired schemas used 1.228 GiB for V2-C and 2.605 GiB for Live including indexes. The existing 20 GiB allocation and instance size stayed unchanged. The temporary database access rule was removed.

A hosted Chrome check selected 2018 and article `1401904`, then opened the same ID and headline in Live. V2-C returned five recommendations in 9.31 seconds of server time and Live returned ten in 34.04 seconds. Both started with `1400430` and `1400824`. These are individual measurements. The 500 ms V2-C goal remains unmet here. Date bounds, exact ID and headline searches worked. The pickers fit 390, 1090 and 1440 pixel viewports. Some V2-C searches timed out during heavy indexing. Phrase and grouped headline searches passed on repeat. Two job history requests returned HTTP 503 during the browser test. All three datasets returned HTTP 200 on a separate history check.

## Render Live ranking and dashboard release, 16 December 2026

Render marked `fbb2085` live at 01:08:08 IST on `News_recommender` from `feature/newsrec-trays-worker`. Automatic deployment was off. Before the manual deploy, Monitoring reported no active processing across the three pipelines. The previous Live features response still included the experimental ranker.

After deployment, the public HTML and all 22 changed CSS and JavaScript files matched the release byte for byte, including the Live tab, Overview diagrams, Monitoring and progress displays. `GET /api/live/features` returned entity and worker settings with entity ranking enabled. The published `RecommendRequest` schema retained the two entity controls and omitted the experimental fields. `GET /api/monitoring/activity` returned all three pipelines with known queue state. These read-only checks did not start an import or submit a recommendation. The next laptop backend startup remains unverified.

## Laptop Live article cleanup, 16 December 2026

The previous process served the updated static files while reporting the old experimental model disabled and unavailable. No backend restart was performed. A later check found no listener on port 5000. The local `v2c_local` database state recorded a ready C snapshot of 200,000 articles built at 00:55:56 IST. The new Python code passed 77 targeted tests with an isolated PostgreSQL and pgvector instance. Checks covered old request fields, existing BM25 tables, typed entity adjustments, unchanged ranks under display calibration, and the worker bundles. Browser checks used sample responses for the normal Live tab, recorded timing rows, evidence drawer and Overview diagram. The next laptop process and Render still need runtime verification.

## Laptop Overview architecture diagrams, 15 December 2026

The local server served the updated HTML, CSS and scripts from the checkout without a restart. A read-only V2-C status check showed 61,696 articles processed during embedding and entity extraction. In an isolated Chrome preview with sample API responses, all 92 component dialogs opened. Both display densities kept every box connected at 14 widths between 320 and 1366 pixels. Checks covered the initial Overview link, stage navigation, motion controls, offscreen pause and reduced motion. The preview made no writes. Node and layout tests passed. Render was outside this laptop check.

## Laptop Overview walkthrough, 15 December 2026

The local server served the updated Overview HTML, scripts and walkthrough CSS byte-for-byte from the checkout without a restart. A read-only V2-C status check showed 42,496 articles processed during embedding and entity extraction. An isolated Chrome preview used sample API responses and checked all 50 steps at 12 widths from 320 to 1366 pixels. Advancing the playback clock verified one pass across all three pipelines, replay, manual navigation, offscreen pause and reduced motion. The preview submitted no writes. Node and layout tests passed. This update was neither deployed to Render nor verified there.

## Laptop Live tab, 15 December 2026

The laptop server returned the new Live navigation button without a backend restart. Read-only V2-C status checks showed the active job advancing from 17,408 to 18,688 articles during embedding and entity extraction. An isolated Chrome session used sample API data at widths from 320 to 1366 pixels. Checks covered tab switching, independent result counts, a simulated Live request, Overview and Search shortcuts, a second Live dataset, no datasets and a failed dataset lookup. No Live imports or real recommendation runs were submitted. Render was unchanged and unverified for this update.

## Laptop Monitoring, 15 December 2026

Chrome opened the local Monitoring page with read-only requests while the same Colab-backed V2-C import continued. Monitoring followed the running dataset even when the picker default differed. The page showed 23,936 processed articles in 187 batches, then 24,064 in 188 after one automatic check. Publication was pending. Browser checks covered expanding process and table details, opening a run, filtering to no results, resetting filters, and widths from 320 to 1440 pixels. Node tests simulated paused jobs, missing counts and stale samples. The page changes were local. Render was not updated or checked for this change.

## Laptop V2-C progress, 15 December 2026

The laptop reported a running V2-C CSV job with a Colab worker on a shared T4. The controller supplied batches and the dataset status supplied processed and staged articles. After the local dashboard change, a Node test using the served JavaScript and live activity and status responses showed 12,160 articles across 95 batches, then 12,416 across 97 in both panels. The same import continued without a server restart. Publication was pending at those checks. This change was local to the checkout.

## Local Kaggle monitoring, 14 December 2026

Local validation uses simulated jobs and test uploads. No GPU allocation or Colab write verified. RDS ingress was limited to Render at inspection. Interactive V2-C CSV import now reuses managed direct access. Before deployment Render reported direct access configured, both workers off and both previous jobs cancelled.

## Worker A queue, 14 December 2026

Render and Kaggle showed V2-C v16 queued with 104,391 GPU seconds available, then cancelled before CSV claim. Local changes extend new A GPU uploads to two hours and distinguish cancellation from database failure.

## Independent RDS routes and Kaggle release, 14 December 2026

Worker A’s Live V2-C batch-512 notebook version 14 reached CANCEL_ACKNOWLEDGED at the provider. Render recorded the end at 21:42 IST with no claim, start or heartbeat. The pending version mentioned in the earlier report is now released.

Render reported commit 4f1d9b4 live. The operator API showed both power switches off, no B job, both direct writers and the relay available, checkpointing enabled and one V2-C destination. The header reported Kaggle off. The served HTML, Kaggle and activity scripts and relevant stylesheets matched the release.

The RDS owner installed B’s separate managed writer and rotation function. Both logins were disabled, the application had execute access to B’s function, and the temporary setup rule was removed. The dedicated group was empty after setup.

On disposable PostgreSQL, 53 worker, studio, GPU control and monitoring tests passed. The 44 Live V2 tests passed on a separate loopback database. The two Node dashboard tests passed. Simulated notebook startup covered all four worker and route combinations, including cancellation before installation. Tests covered shared IP cleanup, revoking B while A continued, a stale provider poll racing Stop and waiting for release. No real GPU or CSV runs were started for these checks. Parallel provider scheduling, throughput and production publication still need a live workload.

## Parallel V2-C jobs, 14 December 2026

Render reported commit d703cdf live. The served HTML, Kaggle and activity scripts and both changed stylesheets matched the checkout. The operator API reported both power switches off, managed direct and checkpoint support on for A, B available with no job, and one V2-C destination. The header reported Kaggle off. An earlier unclaimed A session had a stop request and still awaited provider release.

Disposable PostgreSQL tests covered separate A/B claims, controls, overlapping CSV rejection, unexpected relay row rejection, concurrent same-corpus publications and shutdown. A separate direct checkpoint and relay test retained all three article IDs after simultaneous publication attempts. The tests used simulated models and provider calls. Dashboard tests ran in Node. No new Kaggle runs were submitted. Actual paired GPU scheduling, throughput and concurrent production writes remain unverified.

## Managed direct V2-C recovery, 14 December 2026

Render deployed `642689e`. The operator API returned `v2c_direct=true` and `v2c_checkpoints=true` with Kaggle power off. The served Computation script matched the tested file, including the 10,000-article recovery instructions. The earlier stopped import still had zero published articles and predates this protection. The next managed direct access check or job provisions the checkpoint table. Production writes, retry behavior and speed remain unverified on Kaggle and RDS.

On a disposable local PostgreSQL database, a simulated failed write after 10,000 rows left 10,000 checkpoints and zero published rows. A retry with a different GPU batch size reused the saved block, ran one model batch for the last three rows and saved that remainder. A separate test interrupted grouping, kept the previous articles visible, then retried without model calls. Tests also covered a restricted named-database login, the opt-out, changed digests, input hash mismatch and expiry.

An isolated local run with 10,003 pre-cleaned synthetic articles, deterministic 384-dimensional vectors, simulated inference and an existing HNSW index took 40.72 seconds using the spool and 36.13 seconds with checkpoints. The articles and 90,027 postings matched. An earlier 20,003-row comparison overlapped other database work and took 73.22 and 187.31 seconds respectively. Repeating the 20,003-row comparison in isolation with checkpoints first took 100.16 seconds with protection and 122.44 seconds with the spool. Both paths returned identical articles and 180,027 postings. The local suites passed 92 Python and two Node tests using separate empty and initialized disposable databases. These timings vary with host load and exclude Kaggle-to-RDS latency and real model costs. No production job was started for the measurement.

## Live V2-C anchor selection and saved counts, 14 December 2026

Render served `55e5b21` and the checked HTML, scripts and styles matched the checkout. Read-only checks found RDS available and one V2-C database. `GET /api/v2c/datasets?counts=true` returned **0 committed articles** for `v2c` (schema `live_pipline_v2`). The index remained unpublished, so ranking could only be tested with local fixtures. Kaggle power remained off.

Before deployment, Render showed one V2-C database with an unpublished index and a missing count. The last direct Kaggle job reported 50,000 processed and staged rows across 391 batches, then stopped during article publication. It finished about 59 minutes and 39 seconds after the worker claim with a 60-minute limit. This timing is consistent with the worker stopping 30 seconds before its deadline. No new Kaggle work was started.

The staged checkout passed two Node dashboard tests and 110 Python checks, including tests with disposable PostgreSQL databases. The dashboard test exercises an empty index, a published fixture, selection, random sampling, Run live, changing anchors, clearing results and a stopped job. Database tests covered both zero saved articles and two committed articles with no published snapshot. HTML checks found no duplicate IDs or unbalanced tags. The browser connection was unavailable for visual checks.

## Named V2-C databases and Computation, 14 December 2026

A staged checkout passed the local PostgreSQL tests with disposable databases. The default and a named V2-C schema held the same article IDs with different content. Rebuilding the named database through the CSV endpoint left the default intact. Checks covered duplicate and invalid IDs, access control, article counts, filters, recommendations and job visibility. Local checks used a test worker. Dashboard tests covered status changes and matching the Kaggle database check to the CSV destination.

Before this release, Render was on `c51d7f2`. A read-only check showed Kaggle power off, the last full job ended and zero active worker jobs on all three pipelines. The earlier hosted check below applies to the original database. These local tests did not start a new hosted GPU job.

Render then deployed `1bda041`. The public HTML and eight checked JS and CSS files matched the release. The V2-C list reported one default database, initialized with no published snapshot and creation enabled. The status API rejected an unregistered ID with 404 and an invalid ID with 422. The header endpoint reported power off and the operator dashboard reported no active jobs. Checks were read-only. Browser layout and a hosted import to a new named destination remain unverified.

## Hosted V2-C direct connection verified, 14 December 2026

Render served `d39b04d` with managed direct enabled and the relay off. Repeating initialization returned the prepared V2-C corpus and index. The admin check rejected a request without authorization, and the writer endpoint rejected a request without a job key. Private Kaggle CPU run 11 claimed its job over verified TLS on the primary RDS instance and completed the queue and V2-C permission checks without a notebook database secret. The dedicated group went from zero to one PostgreSQL /32 rule and back to zero. Both original Render ranges remained in place.

After shutdown the operator verified that the writer was disabled, had no active sessions or unrelated writable tables, and could create neither schemas nor objects in public. No pending grants or temporary network rules remained. Master power was off. Private notebook version 12 restored the setup copy. Kaggle reported zero GPU time used or reserved. The database contained zero V2-C articles. A real GPU CSV import and recommendation publication still need verification.

The staged release passed 109 targeted Python tests on two disposable PostgreSQL databases, two Node dashboard tests, JavaScript syntax checks and the production app import check. Local test articles used stand-in inference.

## RDS role provisioning, 14 December 2026

The hosted backend owns the queue and corpus tables and lacks CREATEROLE. Its first managed-direct preflight was rejected before submission. The primary owner installed the restricted rotation function and tested enabling and disabling the dedicated role in one transaction. The operator rule was removed and the writer was left disabled. The Render account retained its existing role attributes.

## Direct RDS setup, 14 December 2026

The optional HTTPS relay passed a private Kaggle CPU check on Render at `b9addad`. A separate CPU probe reached the primary PostgreSQL server after a temporary single-IP rule was added. The probe rule was removed and verified absent. A second, empty ingress group was attached to the same instance. The Render identity received ingress and revoke rights on that group alone. A disposable PostgreSQL check exercised the dedicated writer login, replay rejection, two stubbed articles and power-off.

## V2-C connection path, 14 December 2026

Render served `4f341de`. Twelve consecutive V2-C status reads succeeded and initialization was repeatable. The primary RDS network rules allow the Render ranges only. The direct notebook secret by itself could not supply that network path. The HTTPS relay passed a local PostgreSQL test with stub inference, two sample articles, reuse on retry and rollback on power-off. The targeted runs passed 108 Python tests, two Node tests and the production import check.

## Hosted index and notebook check, 14 December 2026

The subsequent catalog and navigation changes passed 107 Python tests across two isolated loopback databases, both Node dashboard tests and the serving import check. The original V2 lifecycle test needs a fresh database without pre-existing public tables.

Render served `62a5a04`. Verified the Settings flag, prepared the empty V2-C HNSW index and checked that the new endpoint rejected unauthenticated requests. A CPU-only job submitted from Render reached the private notebook and failed at the missing or disabled `NEWSREC_KAGGLE_DATABASE_URL` secret. The dashboard reported the action needed. Power was turned off, the private setup copy restored and GPU usage and reservations were both zero. A hosted CSV build is still unverified. Repeated status reads also exposed intermittent timeouts with the shared 450 ms deadline, prompting a separate catalog deadline.

## Hosted V2-C initialization and Kaggle access, 14 December 2026

Render had `c502490` live. The route was disabled and full jobs were unavailable. Enabled the V2-C route, full Kaggle jobs and remote V2-C writes, configured the Kaggle API connection and verified the redeploy. The protected initialization endpoint created the primary corpus and status showed initialized and unpublished. Confirmed quota access, master power and rejection of a CSV without IDs. Returned power to off. An initial private CPU probe exposed missing Python kernel metadata. A second CPU probe ran and could not read `NEWSREC_KAGGLE_DATABASE_URL`. Restored the private V2-C setup copy. Recheck the notebook grant before relying on GPU builds.

On the laptop, 62 backend tests and the dashboard Node test passed from a staged checkout. A disposable PostgreSQL login with restricted grants completed a zero-payload check and a two-article V2-C publication using stand-in inference. These tests did not run production GPU inference.

## Render deployment target checked before the dashboard update, 14 December 2026

Render's `News_recommender` service in My Workspace reported `f79bf98` live before the dashboard push. It follows `vaibhavsharma731/News_recommender` on `feature/newsrec-trays-worker`. Automatic deployment was off. The service used `requirements-serving.txt` and `api.production_server:app`. For subsequent releases, check the latest live deployment against the pushed commit. A GitHub push alone leaves a manually deployed service on its previous revision.

## Separate worker and CSV controls, 14 December 2026

On the laptop, the backend suite passed 59 tests and the GPU dashboard Node test passed. Chrome checks at 1366 and 390 pixels used the local API, a disposable PostgreSQL database and simulated Kaggle responses. They checked Live Start from power off, the header through verified readiness, backend import and pause, independent V2-C CSV selection, worker conflict routing, submission fields and job-specific pause. No private Kaggle session, hosted database write or Render deployment was tested.

## Monitoring and V2-C setup, 14 December 2026

Local checkout only. The targeted suite passed 57 tests against isolated local PostgreSQL, including authorization, setup, preservation of a published corpus, activity counters and operator-only worker metrics. In Chrome at 390 and 1366 px, checked Monitoring and the Settings flow from an empty database to an initialized, unpublished V2-C corpus. Simulated Kaggle activity exercised progress, a late heartbeat, pause, release and completion. A simulated activity endpoint failure verified the unavailable state. No paid resources, real notebook run, production writes or Render validation were involved in these checks.

## Shared navigation and V2-C evaluation, 14 December 2026

Local checkout only. Verified all seven views in Chrome at 1360 and 390 CSS pixels against a disposable PostgreSQL database with ten synthetic articles and a simulated inference worker. Checked filtered sampling, source reuse, evidence, rating and undo, run history, reruns, JSON export and navigation to Compute. Checked the setup and unavailable states separately. The laptop's configured database had no V2-C index at inspection. No real article data, GPU job or Render deployment was used for this review.

With 100,000 synthetic articles, three local random source queries took 22–33 ms without filters. A term shared by all headlines combined with an ungrouped filter took 249–260 ms. These were warm database picker measurements with readiness stubbed. They exclude connection checkout, ranking, network and image loads. Check representative traffic before making latency claims.

## Full Kaggle CSV jobs, 14 December 2026

Local checkout only. The new tests ran with mocked Kaggle and temporary local PostgreSQL databases. They covered power, duplicate and stale submissions, worker claims, shutdown, provider confirmation, pause, uncertain submissions and notebook packaging. The combined run passed 54 Python tests. Live and Precomputation published sample articles through the new job flow with stand-in models. The V2-C builder and the worker lifecycle were tested separately. Checked dashboard controls with Node and simulated Chrome previews at desktop and mobile widths. Full jobs remain opt-in. Laptop localhost cannot be reached by a Kaggle notebook. No GPU session, RDS transfer, live speed comparison or hosted deployment was performed for this change. The worker secret instructions below apply to model-only runs.

## Kaggle account and hosted dashboard, 14 December 2026

The laptop passed a live Kaggle account check and an authenticated quota read through the dashboard router. Precomputation, Live and V2-C each have a private version 1 setup copy. Kaggle returned the same code cells as the local notebooks. Quick Save consumed no GPU time. Skip **Save setup copy** for these existing notebooks. Grant each notebook access to the Kaggle secret `WORKER_TOKEN` matching the laptop's `REMOTE_MODEL_TOKEN` before starting a run. The Kaggle API token stays on the backend. The previous manual worker tunnels no longer resolved and were disabled locally. No GPU run, secret grant, model throughput or end-to-end job time was verified.

All three standalone Colab downloads worked in the local API check. **Pair & download** required a public HTTPS callback, which was unset on the laptop. Kaggle also supports pairing through private logs.

Render reported the free Singapore service live at `8a34ae8` with automatic deployment off. That revision predates Notebook control. The public homepage returned 200. Requests for `/js/gpu.js`, `/api/admin/control/gpu/header` and `/api/v2c/status` returned 404. The local configuration does not propagate to Render. The V2-C web build still requires the local backend and local PostgreSQL.

## Notebook controls on the laptop, 14 December 2026

Local working tree only. The two regression runs used separate disposable PostgreSQL databases. The 74 tests using the initialized schema and 44 tests using the empty database passed. The Node dashboard test covered provider and pipeline selection, button availability, pause, resume and clearing stale status on connection loss. Tests used fake provider responses, including serialization with `kagglesdk==0.1.39`, and checked the identity proof for all six notebook variants. See `docs/PRECOMPUTE_PERFORMANCE.md` for synthetic payload sizes. No live provider account, GPU session, browser rendering or Render end-to-end timing was verified in this change.

## Notebook organization on the laptop, 14 December 2026

The local checkout has one Kaggle and one Colab notebook per pipeline under `deploy/precomputation/`, `deploy/live_pipeline/` and `deploy/live_v2c/`. All six passed Jupyter schema validation and Python compilation. The three Colab examples ran on CPU using cached weights, an explicit GLiNER snapshot path and existing dependencies. Each optional server ran on loopback with the tunnel replaced by a local check. Health succeeded, unauthenticated embedding returned 401 and authenticated embedding produced 384 dimensions. The existing DeBERTa tokenizer warning and the registered Live GLiNER deprecation warning were still present. These tests did not exercise hosted GPUs, clean hosted installs or external tunnels.

## Live V2-C release checks, 14 December 2026

Render's `News_recommender` service in My Workspace uses the GitHub repository `vaibhavsharma731/News_recommender`, branch `feature/newsrec-trays-worker`, with automatic deployment off. Before the V2-C release it served `d58e7a6` using `requirements-serving.txt` and `api.production_server:app`. Check the latest live deploy against that branch, then compare the live root, `/js/v2c.js` and `/css/v2c.css` with the deployed revision. Check `/api/connection-health` and `/api/v2c/status` separately. The second route returns 404 with default Render settings. A code deploy leaves corpus migration separate.

On the laptop, 90 production and existing pipeline checks and 54 V2 checks passed on disposable databases. A clean Git archive ran the production entry point with Render settings against local pgvector. Tested disabled routes and enabled reads with no C index. In both cases web builds stayed unavailable. Chrome checked both the unavailable status and local setup controls with simulated status responses.

## Live V2-C dashboard on the laptop, 14 December 2026

The new dashboard selects C. The earlier A decision below still applies to a fresh generic V2 index. Local checks used temporary databases. On 100,000 synthetic articles, 1,000 warm loopback HTTP requests succeeded within 500 ms. Single and four-client p95 were 11.32 and 30.86 ms. Raw ANN recall@10 was 97.6% across 25 exact checks. The 445-story replay found 22/22 known direct pairs in the top five but 19 of 60 sources returned nothing and some results referred to different events or locations. See `docs/LIVE_V2C.md` for evidence and limits.

Checked dashboard flows in Chrome including a narrow viewport, a real three-article CPU worker build and reuse, rollback, and a refresh without GPU. The notebook has yet to run on Kaggle GPU. No persistent corpus, Render or AWS changes were made for this dashboard.

## Live V2 clustering on the laptop, 14 December 2026

Implemented optional B, C and D in the local checkout. Keep A as the V2 default. On 30 positive validation lists, C improved nDCG@5 from 0.80756 to 0.81106 with one gain and one decline. D scored 0.80390. On two 4,593-story PostgreSQL replays D recovered 15 of 17 known diagnostic direct pairs versus 14 for A. All modes recovered 22/22 in the separate 445-story replay. On a disposable synthetic database with 100,000 articles, all 4,000 local HTTP measurements and 500 more during a D refresh succeeded within 500 ms. C refresh took 17.01 seconds. See `docs/LIVE_V2_CLUSTERING.md` for partial labels, cost, staleness and release checks. No change to the persistent database, Reader, registered pipelines, cloud deployment or worker.

## V2 ranking and latency revision on the laptop, 13 December 2026

Replayed 445 archived stories using the Live worker on CPU and temporary PostgreSQL databases. The revised scorer retained 22/22 known direct pairs, reduced known poor results from 36 to 24 and increased empty sources from 13 to 19 of 60. Diagnostic NDCG@5 rose from 0.6676 to 0.8055, still below the archived 0.8519 dense/BM25 proxy. GLiNER 2.5 Small, Base and Multi ran offline. No worker or default pipeline change. On a fresh 100,000-row synthetic fixture, local top-five HTTP p95 was 18.28 ms with one client and 30.09 ms with four. All 1,000 measured responses succeeded within 500 ms. See `docs/LIVE_V2_TRIALS.md` for limitations. No cloud, GPU or independent editorial validation.

## Initial independent Live V2 on the laptop, 13 December 2026

The opt-in `live_pipline_v2` package and GET endpoint were tested in temporary loopback databases. No change to the selected Reader pipeline, deployed services or persistent article data. The 100,000-row synthetic test used both HNSW and ordered postings. Final warm HTTP p95 was 9.17 ms for one client and 25.71 ms for four. Raw ANN recall@10 was 96.4% over 50 checks. A small local dump and restore preserved ranked results. CPU execution of the Kaggle worker processed 445 archived stories. A repeat import changed zero. V2 found all 22 labeled direct matches on that development replay with 13 empty sources. On 11 positive groups from an older AI-labeled diagnostic, V2 NDCG@5 trailed the archived dense/BM25 baseline. Keep Live as default pending independent evaluation. See `docs/LIVE_PIPLINE_V2.md` for limitations, mixed writes, capacity and release checks. No V2 deployment, GPU or AWS performance was verified.

## Live default rollout in the local checkout, 13 December 2026

The checkout and Render blueprint default to hybrid Live article retrieval, PostgreSQL text scoring and a bounded bonus for matching stored entities. Corpus BM25 and the experimental ranker remain off. The laptop passed 87 targeted tests in an isolated PostgreSQL database and repeated them with `NEWSREC_LIVE_ENTITY_RANK=0`. A Node DOM simulation checked Hybrid Lab inheritance, overrides, coverage and request JSON with both server defaults and unavailable status. There was no visual browser check.

The Live notebook worker ran on loopback CPU. The test used six CSV articles, a repeat upload and two manually published test stories. The related pair received the maximum 8% bonus. Article ranking made zero embedding, entity or combined worker requests. Both manual monitoring records finished with separate stage timings. Strict export checks and a local restore preserved eight vectors, eight search rows and 69 entity rows. A fresh `api.production_server` test client with `NEWSREC_NEURAL=0` returned the expected follow-up first from the restored database without importing Torch, GLiNER or XGBoost. These checks used disposable databases. Remote Kaggle, RDS and Render were unchanged.

## Live retrieval and local export checks, 13 December 2026

The laptop ran 81 targeted tests on disposable databases. A loopback CPU run of the Live notebook worker ingested six real articles, reused both model outputs on re-upload and restored six 384-dimensional vectors and 53 entity rows with matching checksums. The export check accepted the configured entity version and rejected a wrong version. Transformers warned about the DeBERTa tokenizer regex and the local GLiNER batch API reported deprecation. The pinned extraction recipe was unchanged. This check did not exercise Kaggle GPUs, RDS or Render.

A separate [local replay](../../../../../docs/LIVE_ENTITY_L2.md#local-replay-on-13-december-2026) used 445 articles, 60 sources and partial judgments. All 22 labeled direct pairs remained in the top five. Stricter broader-topic matching reduced labeled unrelated results from 12 to 6 and increased empty story lists from 5 to 8. Typed entity ranking raised PostgreSQL MRR@5 from 0.8778 to 0.9667 on the 15 sources with direct judgments, matching the older adjustment. The same data informed tuning. Independent editorial review and full-size load tests remain outstanding. The primary database was excluded from the experiments.

## Laptop Live data cleanup, 13 December 2026

The laptop PostgreSQL database had no Live schemas or dataset registrations after removing `live_render_demo` and `TEST1` (50,001 articles combined). The cleanup also removed 136 Live execution records, 60 related events and two local `live_db1` dump files, one of which was empty. A fresh connection verified that the 10 Precompute execution records and their two events were unchanged. This observation covers local storage only. Check `public.datasets` and the current schema list again before relying on it.

## Operator status and motion checks, 12–13 December 2026

On the laptop, Chromium captured 40 baseline and 84 updated views at 1440 and 390 pixels using controlled API responses. Walkthroughs covered both Data pipelines, stale telemetry and recovery, simultaneous requests, an unavailable registry, protected Settings, and the separate Reader and Search surfaces. Reduced-motion mode retained the active request count. The [browser capture index](../../../../../docs/operator-ui-audit.md) groups the evidence by feature. The 213 Python tests passed across four disposable PostgreSQL configurations. These checks describe the tested checkout. Read Render deployment history for production status.

## Code reorganization checks, 12 December 2026

The laptop ran all 213 Python tests across the single-store, local CPU, seeded archive and split-store configurations using disposable PostgreSQL databases. FastAPI generated the same OpenAPI document for all 48 paths as commit `788941a`. On the same SQL fixture, fetching maximum views and publication date took two queries on the first lookup before the change and one afterward. A repeat lookup used zero queries in both versions. `tests/test_search_bounds.py` covers the query count, empty tables and isolation between stores.

Chromium exercised Overview, Monitoring and Settings with controlled API responses at 1440 and 390 pixels. Reader markup matched the earlier release at both widths. The largest screenshot difference was two intensity levels per color channel.

## Operator UI release, 11 December 2026

The laptop browser check used the release frontend with controlled API responses for both dataset types, telemetry, a registry outage and Settings authorization. Chromium exercised Overview, Monitoring and the operator dashboard at 1440 and 390 pixels. Reader markup and screenshots were compared against the pre-redesign frontend at both widths. Additional layout checks covered 320, 768 and 1024 pixels. The administrative test used a local fixture token.

The release targets the Render service on `feature/newsrec-trays-worker`. For the currently deployed revision, read the latest deployment marked live, then verify the public `/css/workspace.css`, `/js/monitoring.js` and Overview HTML against that commit. The following snapshot describes the earlier deployment.

## Snapshot from 11 December 2026, Asia/Kolkata

These observations describe the inspected checkout and endpoints on this date. Dataset counts below count registrations.

| Location | Observed | How to recheck |
| --- | --- | --- |
| Render service | The configured public origin responded. Its connection-health endpoint reported connected. The storage control endpoint reported both primary and Supabase online. | The public origin is `https://news-recommender-0j44.onrender.com`. Use read-only `GET /api/connection-health` and `GET /api/admin/control/storage`. |
| Render datasets | Two live registrations and one cached registration with an `sb:` prefix. | `GET /api/datasets` on the same origin. Inspect `pipeline_type` and the selected store. |
| Render inference | Both roles reported a configured endpoint. Precompute reported `off` and Live reported `offline`. Readiness or worker identity can change independently of an application deployment. | `GET /api/models/status`, inspect each entry in `workers`. Record state, omitting worker addresses. |
| Render features | Extraction enabled, entity ranking disabled by default. The Level 2 artifact status was `research_only` with `ready=false`, shadow default true and influence default 0.10. | `GET /api/live/features`. For a particular run inspect the actual request and effective response settings. |
| Render deployment | My Workspace lists `News_recommender` on `feature/newsrec-trays-worker`. The live commit was `e128ae2fcf0eae94e2bef033c4fbcd17f060e3e1`. Deployment finished on 9 December 2026 at 14:28 IST. The laptop had the same commit checked out. | Compare the deployment marked live with local HEAD. [Render deployment](https://dashboard.render.com/web/srv-dca36rojo6nc73a24crg/deploys/dep-dcchfku8bjmc73fkatpg) and [source commit](https://github.com/vaibhavsharma731/News_recommender/commit/e128ae2fcf0eae94e2bef033c4fbcd17f060e3e1). |
| Actual Render startup and build | Singapore, Free plan, Python. The service starts one Uvicorn worker with `api.production_server:app`. Its build command directly upgrades pip and installs `requirements-serving.txt`. The blueprint invokes `bash deploy/install-render.sh`, which implements the optional CPU model installation. Under the observed service command, switching the CPU flag alone skips that install logic. | Compare Render service settings, `render.yaml`, `deploy/install-render.sh` and `requirements-serving.txt`. |
| Render frontend version | The deployed root HTML, `/js/app.js` and `/js/hybrid_lab.js` matched the corresponding local HEAD blobs after newline normalization. All three differed from local `origin/main`. The first two differed from the laptop's uncommitted copies. | Fetch those assets and compare with `git show HEAD:frontend/...` and the working copies. This independently confirms those three public frontend assets. |
| Laptop API and database | PostgreSQL 18 was listening on port 5432. The application port on loopback (5000) had no listener. A read-only query using the laptop settings found two live registrations and zero cached registrations. | Check local listeners and connection health. If the API is down, use a read-only connection to the configured primary database to query `public.datasets`. |
| Laptop schema evidence | Both registered live schemas contained `article_entities`, `article_links` and `article_story_search`. Neither contained `bm25_doc` or `article_recommendations`. This check measured table presence. Entity row coverage and extraction success require separate stats. | For each registry `schema_name` inspect `information_schema.tables`. With the API available, use the dataset-scoped entity stats endpoint. |
| Laptop settings | The local settings file configured PostgreSQL and a Precompute endpoint plus its legacy fallback. The Live URL field there was blank, and a separate role-specific Live settings file existed with a saved endpoint. The cached-store URL key was absent from the inspected settings file. | Check key presence and which settings `api/server.py` restores. A launcher or process can supply additional environment overrides. |

## Source and history

The inspected branch was `feature/newsrec-trays-worker` at `e128ae2` (9 December). Its local remote-tracking ref pointed to the same commit. The local `origin/main` ref pointed to `458b478` (8 December). Other historical refs include the multi-embedding experiment and 384-dimensional migration. Recheck `git status --short --branch`, `git log -1` and current refs before answering version questions.

The laptop already had edits in `.env.example`, `frontend/index.html` and `frontend/js/app.js`. The frontend changes included Local/Cloud Admin labels. Changes to a label do not select a physical database. Untracked material included the historical DOCX, two audit notes, research ZIP, VS Code settings and worker test fixtures. Ignored local scripts and data are cataloged alongside tracked source. A clean clone can have fewer files than this laptop.

| Earlier material | How to interpret it |
| --- | --- |
| `DEPLOY_RDS_RENDER.md` | Documents a reader-oriented deployment with reader SQL. The current `api/production_server.py` also exposes protected editor mutations. Whether a specific deployment can write depends on its DB credentials, configured admin token and worker readiness. Only read operations were exercised for this snapshot. |
| `NewsRecs_doc.docx` | November 23 architecture report. It describes an earlier reranker, pair budgets, timings and a proposed three-month routing policy. For today's model IDs, date rules and budgets start with `config.py`, `api/server.py` and `db/pipeline.py`. |
| `aaa.txt` and `aaaa.txt` | Earlier audit and subsequent fix/benchmark report. Associate a claim with its code revision, dataset, worker and environment before treating it as current. |
| `docs/PRECOMPUTE_PERFORMANCE.md` | Includes implemented pair grouping and measurements, plus a proposed whole-job executor. Trace the current caller and worker endpoints when answering what runs on Kaggle. |
| Research bundle and `models/experimental_ranker/` | The nested ranking results archive contains the same artifact bytes as the repository file. Its SHA-256 was `8d9a7083b61e64c98e7e3f27c62d642cf2cea825c43fcdc333867ac16e39221a`. The manifest, provenance and upstream notebooks describe the draft labels and model selection. File presence and a valid digest establish provenance. Runtime readiness is reported separately. |

For a future live check, use the selected backend's read-only status, dataset and feature endpoints. On a cold start allow a retry. Record the date, origin, role and whether the observation concerns configuration, database contents, model readiness or a particular recommendation. Keep credentials, connection strings, admin tokens and private worker URLs out of the notes.

## 2026-12-14 AWS GPU setup

Verified the private bucket, controller permissions by IAM simulation, and a pending Mumbai processing quota request for one server. A simulated processing job exercised real disposable PostgreSQL, overlapping ID rejection, shutdown, relay claims and publication. AWS opened a support case. Render revision b666c96 served the matching dashboard HTML, scripts and styles. The AWS endpoint returned 401 without admin authorization and 200 with it, power off, no job and quota zero. No paid GPU runtime or throughput verified.

## 2026-12-14 AWS GPU retirement

Removed the AWS Processing integration, empty bootstrap bucket, execution role and dedicated controller policy after confirming no jobs. RDS remained available. The quota support case was still open. A quota alone does not launch compute. Standalone Kaggle attachment uses the local backend.

## 24 December 2026 - Local Design component check

Headless Chrome exercised all 90 steps across the three diagrams in isolation. Each selected title matched the explanation heading. Dashboard tests used mocked article responses.

## 24 December 2026 - Render Design and article picker

Render deployed 40a4cb2 as dep-dcmddeeq1p3s73cu3u10. The homepage included design-view and vc-all. Both scripts returned HTTP 200 with mountDesign and switchPicker respectively. The paired_200k articles endpoint returned 12 rows for size=12.
