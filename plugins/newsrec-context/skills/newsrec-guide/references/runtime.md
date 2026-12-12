# Runtime observations and evidence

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
