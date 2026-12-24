# Project file catalog

408 application, operations, research, configuration and local artifact paths.
Paths are relative to the project root. The catalog omits the navigator itself. The lookup can enumerate installed dependencies, model caches, bytecode and Git internals by filename with --files and --all-files.

## Repository root

| Path | Contents |
| --- | --- |
| .env | Laptop runtime settings. Inspect key presence without exposing values. |
| .env.example | Documented configuration keys and example defaults. |
| .env.worker.live | Laptop persistence for the Live worker endpoint. |
| .gitignore | Source distribution boundaries and exclusions. |
| .python-version | Python runtime requested by this checkout. |
| config.py | Model revisions, token and candidate budgets, scoring controls, switches and pipeline version. |
| DEPLOY_RDS_RENDER.md | Put NewsRec on AWS RDS + Render |
| evaluate.py | Comprehensive Article-to-Article Recommendation Quality Evaluation Suite |
| HOW_TO_RUN_LOCAL.md | How to run News Recommender locally |
| newsrec_live_codex_research_bundle (1).zip | Nested preparation, active learning and model selection archives with notebooks and draft labels. |
| README.md | 📰 Indian Express AI News Recommendation Platform (NewsRec v2.0) |
| render.yaml | Render deployment blueprint, build, entry point and environment defaults. |
| requirements-entities.txt | Optional entity extraction dependencies. |
| requirements-serving.txt | Lean cloud serving dependencies. |
| requirements.txt | Laptop development and ML dependencies. |
| start_local_backend.ps1 | Start the laptop API with its virtual environment and allow the configured frontend origin. |

## .pytest_tmp_check/test_cache_and_wire_format0

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_cache_and_wire_format0/precompute.sqlite3 | Temporary test fixture. |
| .pytest_tmp_check/test_cache_and_wire_format0/v2c.sqlite3 | Temporary test fixture. |

## .pytest_tmp_check/test_notebooks_only_contain_re0/api

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_notebooks_only_contain_re0/api/__init__.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/api/editor_routes.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/api/model_routes.py | Temporary test fixture. |

## .pytest_tmp_check/test_notebooks_only_contain_re0

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_notebooks_only_contain_re0/config.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/model.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/run.py | Temporary test fixture. |

## .pytest_tmp_check/test_notebooks_only_contain_re0/db

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/__init__.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/connection.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/dataset_repository.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/entities.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/job_cancel.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/kaggle_queue.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/live_bm25.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/live_readiness.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/models.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/monitoring_repository.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/pipeline.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/repository.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/db/runtime_settings.py | Temporary test fixture. |

## .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/__init__.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/build.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/checkpoints.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/clustering.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/datasets.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/events.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/evidence.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/ingestion.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/live_pipline_v2/storage.py | Temporary test fixture. |

## .pytest_tmp_check/test_notebooks_only_contain_re0/monitoring

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_notebooks_only_contain_re0/monitoring/__init__.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/monitoring/resource_monitor.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/monitoring/stage_timer.py | Temporary test fixture. |

## .pytest_tmp_check/test_notebooks_only_contain_re0/src

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/__init__.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/calibration.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/compute_control.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/data_loader.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/duplicates.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/entities.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/evidence.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/experimental_ranker.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/inference_cache.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/live_features.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/model_registry.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/recommender.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/reranker.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/retrieval.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/scoring.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/story_signals.py | Temporary test fixture. |
| .pytest_tmp_check/test_notebooks_only_contain_re0/src/taxonomy.py | Temporary test fixture. |

## .pytest_tmp_check/test_v2c_checkpoint_reuses_onl0

| Path | Contents |
| --- | --- |
| .pytest_tmp_check/test_v2c_checkpoint_reuses_onl0/v2c.sqlite3 | Temporary test fixture. |

## .pytest_tmp_live_batch_20261209/test_old_ui_batch_is_accepted_0

| Path | Contents |
| --- | --- |
| .pytest_tmp_live_batch_20261209/test_old_ui_batch_is_accepted_0/job_live_csv_bc161a_small.csv | Temporary test fixture. |

## .pytest_tmp_live_worker_4640/test_old_ui_batch_is_accepted_0

| Path | Contents |
| --- | --- |
| .pytest_tmp_live_worker_4640/test_old_ui_batch_is_accepted_0/job_live_csv_8c9536_small.csv | Temporary test fixture. |

## .pytest_tmp_worker_check/test_old_ui_batch_is_accepted_0

| Path | Contents |
| --- | --- |
| .pytest_tmp_worker_check/test_old_ui_batch_is_accepted_0/job_live_csv_c9ccea_small.csv | Temporary test fixture. |

## .vscode

| Path | Contents |
| --- | --- |
| .vscode/settings.json | Local editor preferences. |

## api

| Path | Contents |
| --- | --- |
| api/__init__.py | Python package initializer. |
| api/admin_routes.py | Protected operational controls for the NewsRec deployment. |
| api/dataset_routes.py | Registry management API and optional lightweight listings for Search and V2-C comparison. |
| api/editor_routes.py | Editor endpoints, Live CSV ingestion, manual publication, embedding preprocessing and historical entity status. |
| api/gpu_routes.py | Provider-bound local Kaggle and Colab URL pairing, notebook controls, explicit Start power opt-in, A/B transport selection, release checks and model-worker exclusion, verified pairing and header states. |
| api/kaggle_bundle.py | Interactive Colab V2-C import and private Kaggle notebook, reviewed sources, pre-install stop check, direct database secrets or one-job HTTPS access. |
| api/kaggle_jobs.py | Colab CSV admission and expiry, Kaggle A/B CSV and CPU check admission, article ID checks, managed direct and HTTPS routing, monitoring and cleanup. |
| api/kaggle_provider.py | Kaggle SDK adapter for separate private A/B notebooks, GPU and CPU runs, quota, downloads and fixed log diagnostics. |
| api/model_routes.py | Process-wide model controls for the NewsRec web application. |
| api/monitoring_routes.py | Recent recommendation outcomes, managed activity, resources, execution summaries, latency and storage. |
| api/production_server.py | Production ASGI entrypoint with protected editor mutations. |
| api/server.py | API assembly, database and V2-C availability, Reader recommendations and per-pipeline serving instrumentation. |
| api/store_routing.py | Select the physical database before opening a session, including on worker threads. |
| api/v2c_direct.py | NEWSREC_KAGGLE_V2C_DIRECT single-use job access, pre-install checks, independent PostgreSQL writers, checkpoint grants and shared IP cleanup. |
| api/v2c_relay.py | A/B job-scoped V2-C HTTPS access, staged row ownership checks and serialized publication. |

## api/recommendations

| Path | Contents |
| --- | --- |
| api/recommendations/__init__.py | Python package initializer. |
| api/recommendations/cache.py | Process-local cache for recommendation responses. |
| api/recommendations/contracts.py | HTTP request model and effective settings shared by recommendation paths. |
| api/recommendations/enrichment.py | Historical entity adjustment experiment, unused by Live recommendations. |
| api/recommendations/live_story.py | Rank Live articles with PostgreSQL retrieval, story rules, editorial boosts, MMR and separate section suggestions. |

## data/articles_batches

| Path | Contents |
| --- | --- |
| data/articles_batches/article_6.csv | Local article corpus batch or selection. |
| data/articles_batches/article_7.csv | Local article corpus batch or selection. |
| data/articles_batches/article_8.csv | Local article corpus batch or selection. |
| data/articles_batches/articles_batch_03.csv | Local article corpus batch or selection. |
| data/articles_batches/articles_batch_04.csv | Local article corpus batch or selection. |
| data/articles_batches/articles_batch_05.csv | Local article corpus batch or selection. |
| data/articles_batches/batch_0_1.csv | Local article corpus batch or selection. |
| data/articles_batches/selected_article.csv | Local article corpus batch or selection. |

## data/articles_batches/large_data

| Path | Contents |
| --- | --- |
| data/articles_batches/large_data/article_8_pick1.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/article_8_pick2.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/ARTICLE_CLEAN_BATCH_01_PART_2.1.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/ARTICLE_CLEAN_BATCH_01_PART_2.2.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/articles_clean_batch_01_part1.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/articles_clean_batch_02.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/articles_clean_batch_03.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/articles_clean_batch_04.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/articles_clean_batch_05_part_1.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/articles_clean_batch_05_part_2.csv | Local article corpus batch or selection. |
| data/articles_batches/large_data/articles_clean_batch_06.csv | Local article corpus batch or selection. |

## data

| Path | Contents |
| --- | --- |
| data/section_taxonomy_audit.json | Local data and taxonomy audit output. |
| data/section_taxonomy_counts.csv | Local data and taxonomy audit output. |
| data/section_taxonomy_summary.json | Local data and taxonomy audit output. |
| data/taxonomy_numeric_baseline.json | Local data and taxonomy audit output. |

## data/uploads

| Path | Contents |
| --- | --- |
| data/uploads/job_2201f4a8_batch_0_1.csv | Job input. |
| data/uploads/job_36760cce_article_6.csv | Job input. |
| data/uploads/job_6c2b36f1_batch_0_1.csv | Job input. |
| data/uploads/job_8769e615_article_8.csv | Job input. |
| data/uploads/job_88071173_article_8.csv | Job input. |
| data/uploads/job_89faefd3_articles_batch_03.csv | Job input. |
| data/uploads/job_b3d154b3_articles_batch_05.csv | Job input. |
| data/uploads/job_ddec2c46_article_7.csv | Job input. |
| data/uploads/job_ebd200d2_articles_batch_04.csv | Job input. |
| data/uploads/job_live_csv_0ac582_articles_clean_batch_04.csv | Job input. |
| data/uploads/job_live_csv_13590b_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_1e48c4_test_articles.csv | Job input. |
| data/uploads/job_live_csv_20fd53_articles_clean_batch_02.csv | Job input. |
| data/uploads/job_live_csv_211a70_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_2a1180_test_articles.csv | Job input. |
| data/uploads/job_live_csv_2b28d3_articles_clean_batch_01_part2.csv | Job input. |
| data/uploads/job_live_csv_2e274c_test_articles.csv | Job input. |
| data/uploads/job_live_csv_35866f_test_articles.csv | Job input. |
| data/uploads/job_live_csv_40cf40_test_articles.csv | Job input. |
| data/uploads/job_live_csv_436d8c_article_8.csv | Job input. |
| data/uploads/job_live_csv_4b5ff4_smoke_live_12.csv | Job input. |
| data/uploads/job_live_csv_5898c6_test_articles.csv | Job input. |
| data/uploads/job_live_csv_5a1c0e_test_articles.csv | Job input. |
| data/uploads/job_live_csv_5ecc8c_test_articles.csv | Job input. |
| data/uploads/job_live_csv_5fe35b_test_articles.csv | Job input. |
| data/uploads/job_live_csv_622d7b_test_articles.csv | Job input. |
| data/uploads/job_live_csv_6fd2f1_article_8_pick1.csv | Job input. |
| data/uploads/job_live_csv_707a91_test_articles.csv | Job input. |
| data/uploads/job_live_csv_797b7f_test_articles.csv | Job input. |
| data/uploads/job_live_csv_7be1eb_test_articles.csv | Job input. |
| data/uploads/job_live_csv_820d4f_test_articles.csv | Job input. |
| data/uploads/job_live_csv_8400ec_test_articles.csv | Job input. |
| data/uploads/job_live_csv_85b7b4_test_articles.csv | Job input. |
| data/uploads/job_live_csv_872046_test_articles.csv | Job input. |
| data/uploads/job_live_csv_90b782_test_articles.csv | Job input. |
| data/uploads/job_live_csv_92799b_test_articles.csv | Job input. |
| data/uploads/job_live_csv_9394e9_articles_clean_batch_05_part_1.csv | Job input. |
| data/uploads/job_live_csv_966326_articles_clean_batch_03.csv | Job input. |
| data/uploads/job_live_csv_9fdbe8_test_articles.csv | Job input. |
| data/uploads/job_live_csv_a538d9_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_ac5e31_live_clean_12.csv | Job input. |
| data/uploads/job_live_csv_b31ce5_test_articles.csv | Job input. |
| data/uploads/job_live_csv_b830b0_test_articles.csv | Job input. |
| data/uploads/job_live_csv_bacf65_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_c1d275_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_c46a7a_test_articles.csv | Job input. |
| data/uploads/job_live_csv_c76681_articles_clean_batch_02.csv | Job input. |
| data/uploads/job_live_csv_c92279_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_ca87f4_test_articles.csv | Job input. |
| data/uploads/job_live_csv_cb5029_test_articles.csv | Job input. |
| data/uploads/job_live_csv_d73b1f_test_articles.csv | Job input. |
| data/uploads/job_live_csv_d9b2a7_test_articles.csv | Job input. |
| data/uploads/job_live_csv_dbfff5_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_dd0b26_probe.csv | Job input. |
| data/uploads/job_live_csv_def495_articles_clean_batch_05_part_2.csv | Job input. |
| data/uploads/job_live_csv_e0b1d4_articles_clean_batch_01_part1.csv | Job input. |
| data/uploads/job_live_csv_e3706b_test_articles.csv | Job input. |
| data/uploads/job_live_csv_e875fb_test_articles.csv | Job input. |
| data/uploads/job_live_csv_ecec34_test_articles.csv | Job input. |
| data/uploads/job_live_csv_eeb336_test_articles.csv | Job input. |
| data/uploads/job_live_csv_f5a447_articles_clean_batch_06.csv | Job input. |
| data/uploads/job_live_csv_f79737_article_8_pick1.csv | Job input. |
| data/uploads/job_live_csv_ff48e8_test_articles.csv | Job input. |

## db

| Path | Contents |
| --- | --- |
| db/__init__.py | Python package initializer. |
| db/connection.py | Database connection, session management, and extension initialization. |
| db/dataset_repository.py | Dataset CRUD, schema isolation, optional per-schema metrics and lightweight registry lists. |
| db/entities.py | Versioned entity storage for historical Live imports and offline tools. |
| db/job_cancel.py | Cached ingestion cancellation and per-job inference activity. |
| db/kaggle_queue.py | A/B power, runs, claims, article ID reservations, temporary CSV and relay payloads and shutdown. |
| db/live_bm25.py | Offline BM25 comparison utilities for disposable research schemas. |
| db/live_readiness.py | Warm live search pages without loading a corpus or model into Python. |
| db/models.py | SQLAlchemy ORM models for news articles, precomputed recommendations, and ingestion jobs. |
| db/monitoring_repository.py | MonitoringRepository — CRUD for execution_records and execution_stages. |
| db/pipeline.py | End-to-end ingestion and precomputation pipeline: |
| db/repository.py | Article and signal persistence with committed compute progress for monitoring. |
| db/runtime_settings.py | Small public settings store for deployment-wide operational configuration. |

## deploy

| Path | Contents |
| --- | --- |
| deploy/build_colab.py | Generate three standalone Colab notebooks with optional dashboard workers. |
| deploy/build_kaggle_v2c.py | Generate the authenticated Live V2-C notebook from the Live worker. |
| deploy/install-render.sh | Serving dependencies and optional CPU model installation. |
| deploy/kaggle_job.py | Kaggle CPU database checks, V2-C checkpoint handoff and single-run GPU executor for direct and relayed jobs. |
| deploy/kaggle_live_worker.py | NewsRec live worker notebook source. |
| deploy/kaggle_relay.py | Kaggle V2-C HTTPS client, digest checks, CSV inference and result uploads. |
| deploy/README.md | Backend processing, full Kaggle jobs, Kaggle worker Start, pairing, V2-C relay, database grants, recovery and manual URLs. |

## deploy/live_pipeline

| Path | Contents |
| --- | --- |
| deploy/live_pipeline/colab_live_worker.ipynb | Colab Live BGE embeddings with optional worker. |
| deploy/live_pipeline/kaggle_live_worker.ipynb | Runnable BGE-only Live Kaggle worker and tunnel. |

## deploy/live_v2c

| Path | Contents |
| --- | --- |
| deploy/live_v2c/colab_live_v2c.ipynb | Colab V2-C embedding and extraction with ordered IDs and optional worker. |
| deploy/live_v2c/kaggle_live_v2c.ipynb | Kaggle GPU worker for V2-C builds with ordered article IDs. |

## deploy/precomputation

| Path | Contents |
| --- | --- |
| deploy/precomputation/colab_precomputation.ipynb | Colab Precompute embeddings and cross-encoder with optional worker. |
| deploy/precomputation/kaggle_precomputation.ipynb | Runnable Precompute Kaggle embedder, cross-encoder and tunnel. |

## deploy/rds

| Path | Contents |
| --- | --- |
| deploy/rds/create_reader.sql | Reader-role privileges for an RDS deployment. |
| deploy/rds/preflight.sql | Check export readiness, including Live search rows and optional entity consistency. |
| deploy/rds/setup_v2c_writer.sql | One-time V2-C writer provisioning and bounded password rotation for the queue owner. |
| deploy/rds/worker_b.py | Owner-only migration generator for the separate worker B login and rotate_writer_b function. |

## docs

| Path | Contents |
| --- | --- |
| docs/Indian_Express_News_Recommendation_System.docx | Indian Express News Recommendation System. |
| docs/LIVE_ENTITY_L2.md | Live article ranking and the historical entity experiment |
| docs/LIVE_PIPLINE_V2.md | Independent Live V2 research, runbook, scale tests and rollout gates. |
| docs/LIVE_V2_CLUSTERING.md | V2-A through D research, quality and latency comparison, refresh and rollback. |
| docs/LIVE_V2_TRIALS.md | V2 quality, model trials, 500 ms HTTP measurements and limitations. |
| docs/LIVE_V2C.md | Live V2-C setup, archive preparation and fresh HNSW comparisons, early results, signal counts, event evidence, sampling, evaluation, export, controls and performance. |
| docs/operator-ui-audit.md | Visual inventory of operator controls, request and job states, and desktop and mobile captures. |
| docs/operator-ui-captures.pdf | Bookmarked desktop and mobile screenshots before and after the operator UI changes. |
| docs/PRECOMPUTE_PERFORMANCE.md | Precompute pipeline performance |

## frontend/css

| Path | Contents |
| --- | --- |
| frontend/css/admin.css | Styles for admin. |
| frontend/css/animations.css | Styles for animations. |
| frontend/css/archive.css | Article picker, Live filters, selected story, independent match count, ranking options, timing and results. |
| frontend/css/base.css | Styles for base. |
| frontend/css/cards.css | Styles for cards. |
| frontend/css/editor.css | Styles for editor. |
| frontend/css/evaluator.css | Styles for evaluator. |
| frontend/css/gpu.css | Responsive Kaggle A/B controls, master power, CSV job fields, timings and GPU quota. |
| frontend/css/header.css | Styles for header. |
| frontend/css/hero.css | Styles for hero. |
| frontend/css/layout.css | Workbench layout, Overview activity and shortcuts, and responsive workspace grids. |
| frontend/css/monitoring.css | Responsive pipeline progress, measured values, server resources, storage, reader requests and expandable run history. |
| frontend/css/operations.css | Computation tabs, matching backend and Kaggle job panels, datasets, request traffic, stages, stale server readings and reduced motion. |
| frontend/css/pipeline_guide.css | Animated Design steps and responsive grouped Overview diagrams, sticky walkthrough controls, step reveals, compact layout and detail dialog. |
| frontend/css/rightpanel.css | Styles for rightpanel. |
| frontend/css/search.css | Styles for search. |
| frontend/css/sidebar.css | Styles for sidebar. |
| frontend/css/tabs.css | Precompute and Search controls and discovery styling. |
| frontend/css/toast.css | Styles for toast. |
| frontend/css/v2c.css | Shared Live and V2-C cover and panels, V2-C three-column dashboard, pool and filtering panels, early matches, signal details, sticky review bar, inline history, mobile layout and Computation form. |
| frontend/css/variables.css | Styles for variables. |
| frontend/css/workspace.css | Shared palette and navigation across nine views, Overview cover and activity panels, Monitoring badge and header, Settings and reduced motion. |

## frontend/css/media

| Path | Contents |
| --- | --- |
| frontend/css/media/printing-press.webp | Newspaper printing press photograph used on the Overview cover. |

## frontend

| Path | Contents |
| --- | --- |
| frontend/favicon.svg | Application favicon. |
| frontend/index.html | Design tab, pool and filtering controls, Overview pipeline architecture controls and detail dialog, separate Precompute, Live, Live V2-C and Search views, backend, Kaggle and Colab tabs, named V2-C forms and event key filter, Kaggle power and expandable Monitoring sections, IDs, styles and scripts. |

## frontend/js

| Path | Contents |
| --- | --- |
| frontend/js/activity.js | Active jobs, dataset-matched V2-C article counts, average rate, heartbeat age, worker status, index publication, idle summary, traffic and navigation badge. |
| frontend/js/admin.js | Operator settings for connections, storage, named datasets, V2-C article counts, setup and build routing, workers and AWS actions. |
| frontend/js/api.js | ConnectionManager, selected API origin, admin session, header and activity polling, lightweight dataset lists, V2-C setup and request helpers. |
| frontend/js/app.js | Workspace navigation and Design activation, V2-C direct startup, deferred loading of other desks, laptop compute and Overview diagram links, masthead, article shortcuts, connection labels and dataset selection. |
| frontend/js/archive_navigator.js | Shared article filters and paging with optional Live search scopes and inclusive date controls. |
| frontend/js/editor.js | Live dataset availability, three Computation routes, backend pipeline and dataset selection, CSV upload, Live publication, preprocessing and job polling. |
| frontend/js/evaluator.js | Recommendation evaluation cards and comparison interactions. |
| frontend/js/gpu.js | Laptop model URLs, local V2-C article and batch progress across URL and backend panels, interactive Colab imports, single Kaggle dashboard, pickup limits and alerts, phase timers, GPU samples, staging, saved and reused rows, controls, quota, header and cached notebook status for Monitoring. |
| frontend/js/hero.js | Hero panel and its data rendering. |
| frontend/js/hybrid_lab.js | Standalone Live article selection, result count, retrieval controls, coverage, timings and ranking evidence. |
| frontend/js/monitoring.js | Visible-page polling, measured server resources, stale samples, storage tables, reader response times, run filters, trends and recorded stage details. |
| frontend/js/overview.js | Overview registry counts, recent articles routed to Precompute or Live, processing history, navigation, architecture map startup and initial fragment alignment. |
| frontend/js/pipeline_guide.js | Interactive Design tab and Overview maps for Precompute, Live and Live V2-C with grouped steps, boost examples, detail dialogs and a narrated walkthrough. |
| frontend/js/request_activity.js | Show overlapping browser API calls in the shared masthead and exclude intentional cancellations from failures. |
| frontend/js/state.js | Shared browser session state and defaults. |
| frontend/js/tabs.js | Saved article feed, pinned stories from Overview and Search, archive queries and Search dataset selection without storage scans. |
| frontend/js/ui.js | Shared rendering and article evidence drawer. |
| frontend/js/v2c.js | V2-C databases, scrolling pool, filters, paired Live anchors, saved similarities switch and actual retrieval method, early matches, publication order, freshness, signal counts, GLiNER matches, group evidence, ratings, timing, export and Computation-only builds. |

## live_pipline_v2

| Path | Contents |
| --- | --- |
| live_pipline_v2/__init__.py | Python package initializer. |
| live_pipline_v2/__main__.py | Live V2 corpus, clustering, recommendation, evaluation and benchmark commands. |
| live_pipline_v2/archive_neighbors.py | Build exhaustive cosine shortlists offline and verify the snapshot and vectors before installing IDs for V2-C archive reads. |
| live_pipline_v2/benchmark.py | Measure database or loopback HTTP lookup times, successes and errors. |
| live_pipline_v2/build.py | Validate CSV, stage model outputs locally or in RDS and acquire the V2-C publication lock. |
| live_pipline_v2/checkpoints.py | Managed direct V2-C 10,000-row RDS checkpoints, retry validation, publication and cleanup. |
| live_pipline_v2/clustering.py | Build or remove chronological event and narrative postings and explain affinity to the first report. |
| live_pipline_v2/controls.py | Request-scoped retrieval and scoring switches for Live V2-C. |
| live_pipline_v2/datasets.py | V2-C database registry, validated schema names, scoped SQL, neighbor table access and saved article counts with a fallback for missing snapshots. |
| live_pipline_v2/evaluation.py | Replay partial newsroom pair labels. Unjudged results remain unknown. |
| live_pipline_v2/events.py | Check event conflicts and recurring news bulletins in V2. |
| live_pipline_v2/evidence.py | Build small, explainable event groups and retrieval keys once per publication. |
| live_pipline_v2/ingestion.py | Shared Kaggle and exclusive CLI writer locks, publication_lock, worker contract, inference and legacy import. |
| live_pipline_v2/jobs.py | Local CSV upload, V2-C build or event refresh, stage counters and progress timestamps. |
| live_pipline_v2/ranking.py | Check V2 evidence, report shared typed names and score contributions, rank matches and apply optional cluster diversity. |
| live_pipline_v2/retrieval.py | V2 vector, lexical, cluster and link retrieval with fresh HNSW or generation-checked archive and process neighbor reuse, signal_report, retrieval paths, event keys and archive search breadth. |
| live_pipline_v2/routes.py | Generic Live V2 read API and shared time and concurrency limits. |
| live_pipline_v2/scale_fixture.py | Synthetic capacity fixture. Only usable in a new local newsrec_probe_* database. |
| live_pipline_v2/storage.py | Publish V2 articles, check writer privileges and HNSW availability, index groups and invalidate C snapshots. |
| live_pipline_v2/studio.py | V2-C databases, hosted reads with inline registration and HNSW depth, status, protected setup, cached filters for fully visible publications, IST years, event key filter, paging, preview, deadlines, event membership checks and local compute. |

## models/experimental_ranker

| Path | Contents |
| --- | --- |
| models/experimental_ranker/experimental_ranker.joblib | Serialized Level 2 research model. See adjacent manifest and provenance. |
| models/experimental_ranker/manifest.json | Expected artifact digest, inputs, classes and research metadata. |
| models/experimental_ranker/PROVENANCE.md | Experimental ranker provenance |

## monitoring

| Path | Contents |
| --- | --- |
| monitoring/__init__.py | Python package initializer. |
| monitoring/activity.py | Process-local recommendation timing, inflight counts, empty results and errors for three pipelines. |
| monitoring/resource_monitor.py | Resource snapshot and background monitoring for NewsRec v2.0. |
| monitoring/stage_timer.py | Lightweight stage-timing primitives for NewsRec v2.0 monitoring. |

## research/event_entity

| Path | Contents |
| --- | --- |
| research/event_entity/baseline_cost.py | Event and entity evaluation reference data. |
| research/event_entity/challenge.py | Focused positive anchors to probe coverage in editorially rare categories. |
| research/event_entity/collect.py | Run from the repository root with the project interpreter. |
| research/event_entity/compare_live_bm25.py | Offline lexical comparison on a fixed pool. This does not replay Live ranking. |
| research/event_entity/copy_probe.py | Find potential copies within the raw V2 candidate window, before deduplication. |
| research/event_entity/duplicate_controls.py | Supplement the random sources with verified-copy controls from a bounded recent slice. |
| research/event_entity/evaluate.py | Evaluate frozen, provisional headline and pair references against local outputs. |
| research/event_entity/evaluate_live.py | Historical replay of judged Live pairs. Current Live ignores the entity overrides used by this experiment. |
| research/event_entity/evaluate_v2_archive.py | Read archived lists, corpus features and V2 ranking diagnostics. |
| research/event_entity/full_body.py | Stream a small additional benchmark to the isolated model worker over stdin. |
| research/event_entity/headline_reference.json | Event and entity evaluation reference data. |
| research/event_entity/infer.py | Run once per model with the isolated Python interpreter, after collect.py. |
| research/event_entity/pair_reference.csv | Event and entity evaluation reference data. |
| research/event_entity/report.py | Render the Markdown result into ooo/ using the measured local outputs. |
| research/event_entity/v2_cluster_trials.py | Compare V2 cluster rankings and replay retrieval on an isolated local probe. |
| research/event_entity/v2_models.py | Run offline entity and embedding candidates on local news samples. |
| research/event_entity/v2_rank_trials.py | Compare BM25, LambdaMART, embedding and diversity rankings. |
| research/event_entity/v2_trials.py | Score entity spans, thresholds and direct story recovery. |

## scratch

| Path | Contents |
| --- | --- |
| scratch/_inspect_large.py | Inspect Hive dump column, post-type and domain distributions. |
| scratch/_inspect_large2.py | Check Hive dump line widths, column counts and record types. |
| scratch/extract_large_articles.py | Stream the 8GB Hive dump in large_data/, keep unique real articles, |
| scratch/keyword_drawer_check.json | keyword drawer check. |

## scratch/entity_run

| Path | Contents |
| --- | --- |
| scratch/entity_run/articles.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/baseline_body.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/baseline_headline.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/baseline_lead.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/baseline_stats.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/bm25_ab.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/challenge.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/copy_controls.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/copy_probe.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/counts.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_md_body.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_md_candidate.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_md_challenge.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_md_full.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_md_headline.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_md_lead.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_md_stats.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_sm_body.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_sm_candidate.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_sm_challenge.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_sm_full.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_sm_headline.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_sm_lead.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/en_core_web_sm_stats.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/gliner_body.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/gliner_candidate.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/gliner_challenge.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/gliner_full.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/gliner_headline.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/gliner_lead.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/gliner_stats.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/pairs.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/sample.json | Entity research input, intermediate result or measurement. |
| scratch/entity_run/timings.json | Entity research input, intermediate result or measurement. |

## scripts

| Path | Contents |
| --- | --- |
| scripts/audit_section_taxonomy.py | Read-only audit of every registered dataset; exports counts and mapping coverage. |
| scripts/backfill_story_metadata.py | Incrementally backfill live story metadata without re-embedding articles. |
| scripts/benchmark_live_entity.py | Benchmark legacy entity request settings against a running Live API. |
| scripts/benchmark_live_latency.py | Measure real HTTP requests for distinct articles with response caching bypassed. |
| scripts/benchmark_live_story.py | End-to-end live HTTP benchmark with honest concurrency throughput/percentiles. |
| scripts/benchmark_precompute.py | Precompute pipeline benchmark: per-article vs cross-article rerank batching. |
| scripts/diagnose_cached_pipeline.py | Empty file in this checkout. |
| scripts/evaluate_live_judgments.py | Compute editor-graded live metrics from JSONL result/judgment records. |
| scripts/explain_live_retrieval.py | Print EXPLAIN (ANALYZE, BUFFERS) for live HNSW, lexical and reverse-link branches. |
| scripts/repair_process_embeddings.py | Targeted repair for embeddings generated from the wrong text. |

## src

| Path | Contents |
| --- | --- |
| src/__init__.py | Python package initializer. |
| src/calibration.py | Confidence Score Calibrator (Platt Scaling & Empirical Probability) |
| src/compute_control.py | Cooperative batch pause and stop, stage, job counters, update times and idle notification. |
| src/data_loader.py | Step 1 - Load the CSV and clean it. Every cleaning rule here comes from the EDA findings. |
| src/duplicates.py | Conservative result-level suppression for the experimental profile. |
| src/entities.py | GLiNER client for V2 ingestion and utilities for historical entity records. |
| src/evidence.py | Deterministic Evidence Extraction & Reason Formulation |
| src/experimental_ranker.py | Offline five-class research model and 47-feature schema. Live requests and worker bundles exclude it. |
| src/inference_cache.py | Bounded local SQLite checkpoints for matching remote inference batches. |
| src/live_features.py | Conservative score adjustment for matching stored Live entities. |
| src/model_registry.py | One shared copy of each neural model per process (local or remote cloud GPU). |
| src/recommender.py | Step 4 - The recommender: puts everything together. |
| src/reranker.py | Step 3 - The reranker (cross-encoder). |
| src/retrieval.py | Step 2 - The search engines. |
| src/scoring.py | Shared domain multipliers, retrieval score normalization, signal agreement for other ranking paths and MMR. |
| src/story_signals.py | Cheap, deterministic story signals for the PostgreSQL live pipeline. |
| src/taxonomy.py | Audited CMS taxonomy. Identity aliases do not collapse different beats. |

## tests

| Path | Contents |
| --- | --- |
| tests/conftest.py | Entry points include models_on. |
| tests/gpu_dashboard.test.js | Node checks for scrolling, filter restoration, V2-C anchor selection, saved and forced HNSW repeats, provisional and final results, cancellation, local article and batch counters, unavailable status, pipeline and provider selection, job controls, secondary status in the header and connectivity. |
| tests/monitoring_dashboard.test.js | Node checks for the active V2-C dataset, running and paused jobs, request samples, missing values, stale resources and conditional history columns. |
| tests/pipeline_guide.test.js | Node tests for the three Overview maps, nested groups, walkthrough controls, component coverage and boost arithmetic. |
| tests/test_admin_control.py | Regression coverage includes test_admin_status_is_public, test_worker_status_available_without_aws_control. |
| tests/test_all_sections_e2e.py | Regression coverage includes test_mmr_vectorised_equivalent, test_bm25_postings_by_pos_built. |
| tests/test_cached_cancel_integration.py | Regression coverage includes test_device_during_remote_call_and_fallback, test_forward_and_reverse_rollback. |
| tests/test_cached_precompute.py | Regression coverage includes test_reuses_neural_scores_but_refreshes_keyword_scores, test_version_mismatched_fallback_is_rescored. |
| tests/test_dataset_isolation.py | Regression coverage includes test_public_schema_is_not_a_dataset, test_create_and_isolate_dataset. |
| tests/test_deploy_notebooks.py | Check notebook pairs, generated Colab code, routes and opt-in authentication. |
| tests/test_engine_v2.py | Regression coverage includes test_copy_filter_keeps_distinct_followup, test_bm25_matches_hand_calculation_and_updates_transactionally. |
| tests/test_frontend_layout_structure.py | DOM checks for independent Precompute, Live, Live V2-C and Search workspaces, editor and admin panels and Overview maps. |
| tests/test_gpu_control.py | Notebook pairing, Kaggle adapter contract, controls and checkpoint tests. |
| tests/test_industrial_live_pipeline.py | Regression coverage includes test_recommendation_cache_ttl_and_hits, test_industrial_hybrid_candidate_retrieval. |
| tests/test_kaggle_jobs.py | Colab job lifecycle, manual Kaggle and Colab proof and disconnect validation, A/B power, CSV reservations, direct writer isolation, concurrent publication, CPU checks, stop races, packaging and release tests. |
| tests/test_live_cache_invalidation.py | Regression coverage includes test_failed_partial_ingestion_invalidates_recommendation_cache, test_runtime_invalidation_clears_recommendation_cache. |
| tests/test_live_csv_batch_validation.py | Regression coverage includes test_old_ui_batch_is_accepted_and_bounded. |
| tests/test_live_csv_upload_e2e.py | Regression coverage includes test_live_csv_upload_and_status. |
| tests/test_live_entity_l2.py | Regression coverage includes test_live_ignores_legacy_environment_switches, test_live_ignores_stored_entities_and_legacy_requests. |
| tests/test_live_pipline_v2.py | Test V2 serving, clustering, conflict checks, refresh and rollback. |
| tests/test_live_preprocessing.py | Regression coverage includes test_live_preprocessing_pipeline_b, test_live_preprocessing_ignores_existing_entity_gaps. |
| tests/test_live_process_contract.py | Regression coverage includes test_old_live_worker_disables_entity_requests, test_embed_and_process_produce_equivalent_bge_embeddings. |
| tests/test_live_readiness.py | Regression coverage includes test_warming_requires_room_for_all_search_relations_and_reserve, test_startup_uses_database_warmup_without_neural_engine. |
| tests/test_live_story_ranking.py | Regression coverage includes test_live_replay_preserves_unjudged_results_and_direct_denominator, test_cached_budget_search_without_models. |
| tests/test_model_activation.py | Regression coverage includes test_fresh_server_and_monitor_leave_neural_libraries_unloaded, test_off_allows_live_articles_but_guards_neural_work. |
| tests/test_monitoring_activity.py | Check job progress, API traffic counters, header status and protected activity fields. |
| tests/test_phase1_discovery.py | Regression coverage includes test_combined_filters_count_and_list_match, test_deterministic_pagination_and_sorting. |
| tests/test_pipeline_c_migration.py | Regression coverage includes test_model_name, test_model_revision. |
| tests/test_precompute_batching.py | Regression coverage includes test_batched_group_matches_per_article_reference, test_reverse_batches_pairs_across_source_articles. |
| tests/test_production_server.py | Regression coverage includes test_recommend_reaches_request_validation_without_operator_token, test_reader_and_static_routes_remain_available. |
| tests/test_schema_isolation_regression.py | Regression coverage includes test_schema_does_not_leak_between_threads, test_schema_survives_commit_and_recheckout. |
| tests/test_search_bounds.py | Regression coverage includes test_bounds_query_count_and_store_isolation. |
| tests/test_section_taxonomy.py | Regression coverage includes test_safe_normalization, test_identity_does_not_collapse_distinct_business_beats. |
| tests/test_split_storage.py | Regression coverage includes test_default_dataset_routes_to_cached_storage, test_default_reader_status_is_empty_until_supabase_dataset_exists. |
| tests/test_stage2_regression.py | Regression coverage includes test_quota_scaling, test_dense_only_rank_restriction. |
| tests/test_strategy_e.py | Regression coverage includes test_same_umbrella_same_subsection, test_same_umbrella_diff_subsection. |
| tests/test_two_pipeline_separation.py | Test table isolation, manual Live ingestion and full and lightweight registry filtering. |
| tests/test_v2c_scale.py | Opt-in 100,000-row V2-C synthetic HTTP and nearest-neighbor checks. |
| tests/test_v2c_studio.py | Test V2-C setup, forced HNSW, archive reuse and invalidation, hosted reads, published filter counts, relay, restricted publication, recovery, rollback, sampling, all eight signals, preview, editorial links, GLiNER matches, group evidence, deadlines and worker contract. |
