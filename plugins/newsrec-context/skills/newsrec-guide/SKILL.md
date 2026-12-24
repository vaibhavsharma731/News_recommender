---
name: newsrec-guide
description: Use for questions or changes about the Indian Express NewsRec news recommender, including its local or Render deployment, Kaggle and Colab workers, cached and live pipelines, datasets, ranking, feature switches, UI, operations, tests, and historical research. Locate the owning code and distinguish configured, active, offline, and research-only components.
---

# NewsRec project guide

Start with the user's symptom or question. Identify the backend (laptop or Render), registered dataset (cached, live or V2-C) and its schema, and the operation (ingest, serve, backfill or benchmark). For Settings → Kaggle power and the Computation tabs (connected backend, Kaggle and URL) start with `deploy/README.md`, `api/gpu_routes.py`, `frontend/js/gpu.js` and `frontend/js/editor.js`. Each tab selects its own pipeline. The URL form mirrors the backend destination for that pipeline. The optional model worker uses the backend pipeline. For interactive V2-C CSV imports use Worker A and a fresh Colab notebook from `api/kaggle_bundle.py`. Trace full jobs through `api/kaggle_jobs.py` and `deploy/kaggle_job.py`. The deployment guide lists separate Kaggle and Colab files for Precomputation, Live and Live V2-C. For paired Live and V2-C datasets, date and search filters, saved counts, Computation and production review start with `docs/LIVE_V2C.md`. For the generic Live V2 CLI start with `docs/LIVE_PIPLINE_V2.md`. For V2 comparisons, GLiNER 2.5 trials and the 500 ms target see `docs/LIVE_V2_TRIALS.md`. For V2-A/B/C/D event and narrative clustering, the default decision, refresh and rollback see `docs/LIVE_V2_CLUSTERING.md`. The earlier Precompute worker also uses the name V2.

Use Computation → URL for either laptop inference or an interactive Live V2-C import. For laptop inference unlock Settings on Laptop, choose a pipeline, download its standalone notebook and use a runtime you control that allows remote serving. Match WORKER_TOKEN to REMOTE_MODEL_TOKEN, enable START_WORKER, connect the HTTPS trycloudflare.com URL and use Run live. For local V2-C article and batch counts see `readLocalV2cProgress` in `frontend/js/gpu.js` and the [Computation controls](references/features.md#manual-kaggle-and-colab-model-urls). Disconnect restores the previous model. Stop the runtime separately. Managed free Colab users should use the interactive import instead.

For a pasted standalone Kaggle URL use Computation → URL → Kaggle or the laptop’s Optional model worker on the laptop. See api/gpu_routes.py manual_worker. The SageMaker GPU integration has been retired.

The dashboard exposes only primary Kaggle jobs. Secondary worker fields remain for existing API clients. Check transport, named database, pinned notebook version and stop status. See [worker routing](references/architecture.md) and [power and recovery](references/features.md).

For interrupted managed direct V2-C imports, trace `NEWSREC_KAGGLE_V2C_CHECKPOINTS` from `api/kaggle_jobs.py` through `live_pipline_v2/checkpoints.py`. Check the Computation counters for confirmed saves and reused rows separately from published articles.

The Design tab opens a step-by-step flow for Live V2-C, Precompute and Live in frontend/js/pipeline_guide.js. Live V2-C defaults to Pool Selection. Open Filtering Selection for search and sampling. The dashboard has four separate tabs for reading articles. Precompute opens saved matches, Live opens the registered Live dataset, Live V2-C uses a separate database and Search queries a cached or Live dataset. The saved role for Precompute is still `reader`. Start at `setAppRole` in `frontend/js/app.js`. For Live ranking and timing follow `frontend/js/hybrid_lab.js`. Data imports stay in Computation.

For the Live V2-C Design dialog and Anchor pool see the operator controls in references/features.md. For the Overview architecture maps on both backends, follow `#pipeline-walkthrough`, `PipelineGuide.mount` in `frontend/js/pipeline_guide.js` and the [operator controls](references/features.md#operator-controls). The grouped diagrams explain each pipeline’s default article path. Play walkthrough reveals and explains each step. Live uses BGE without GLiNER or XGBoost. The separate Live V2-C worker still extracts entities. Use Monitoring for current job counts.

For Monitoring activity, trace `frontend/js/activity.js` through `api/monitoring_routes.py` to `api/gpu_routes.py` and `monitoring/activity.py`. For article counts follow the active dataset to `/api/v2c/status` in `live_pipline_v2/studio.py`. Check the notebook connection, compute job and recommendation counters separately. `frontend/js/monitoring.js` handles server readings, storage, response times and execution details. For named Live V2-C databases check `frontend/js/admin.js`, `live_pipline_v2/datasets.py` and `can_initialize` in `live_pipline_v2/studio.py`. Trace the dataset ID from the picker to publication and evaluation.

| If the question concerns | Start here |
| --- | --- |
| A data flow, score, candidate, write, UI action, test, or repository boundary | [Architecture and routes](references/architecture.md) |
| Something missing, switched off, slow, experimental, or available only on one worker | [Features and controls](references/features.md) |
| The deployed version, a laptop discrepancy, credentials configuration or a historical claim | [Runtime observations and evidence](references/runtime.md) |
| A particular file, including an untracked script, data export or notebook | [File catalog](references/files.md) |

For implementation questions, open the pointed-to source and relevant test in the current working tree. Find the real path and line number before citing it. For UI questions follow the frontend request into its API handler, then through dataset and store selection. For availability questions separately establish the flag, the artifact or data prerequisites, worker reachability and the request options. State the date and scope of runtime evidence.

## Looking up a name

Run the bundled Python 3 script from the skill directory or use its absolute path. It reads local files and needs only the standard library. Examples below use a shell with the repository as its working directory. Use the installed copy's script path when working elsewhere.

~~~powershell
python plugins/newsrec-context/skills/newsrec-guide/scripts/lookup.py --find retrieve_live_story_candidates
python plugins/newsrec-context/skills/newsrec-guide/scripts/lookup.py --find live_feature_settings
python plugins/newsrec-context/skills/newsrec-guide/scripts/lookup.py --files archive
~~~

Search for a literal function, API suffix, flag, selector or filename. Notebook hits show cell and cell-relative line. For a natural-language question choose terms from the maps first. For router endpoints use the decorator suffix, e.g. /upload-live-csv. The lookup returns locations only. It searches the working tree including local edits and ignored project scripts. Application code, notebook cells and tests are searchable. Runtime settings files, binary artifacts, data records and research outputs are indexed by path. Add --all-files to a filename lookup to include dependency and cache paths.

The lookup prefers an explicit --root, then the current checkout, NEWSREC_ROOT, the plugin source checkout, and the original laptop checkout. If several copies exist, use --root to select the intended one. When the checkout is unavailable, consult the bundled file catalog.

To explain a Live V2-C match, open **Ranking evidence**. For **Same event** cards use **Why were these grouped?**. Trace `explainMatch` and `groupProof` in `frontend/js/v2c.js` to `explain_event` in `live_pipline_v2/studio.py` and the [feature guide](references/features.md).

## Maintaining the guide

Treat guide maintenance as part of every NewsRec change. Edit the plugin source under `plugins/newsrec-context/` in the checkout that owns the change.

1. Review the files and behavior changed in the task, including new, renamed and deleted files. Follow the affected flow across the browser, API, database and workers as applicable. Check the actual implementation and relevant tests.
2. Update [architecture and routes](references/architecture.md) for changes to ownership, entry points or data flow. Update [features and controls](references/features.md) for changes to defaults, switches, prerequisites or effective behavior. Remove stale pointers from each affected page. Record local edits as local. Add a dated entry to [runtime observations](references/runtime.md) when you verify a change on the laptop or Render. Preserve the date and meaning of earlier observations.
3. Check the file catalog with the command below. If the checkout's inventory or a file description changed, update any affected descriptions in `scripts/lookup.py`, run the same command with `--write-catalog`, and check again. The catalog includes laptop-only material. When working in a partial checkout, verify apparent deletions against the checkout used to maintain the catalog before regenerating it.
4. When the plugin contents change, increment the version in `.codex-plugin/plugin.json` and reinstall the package from its local marketplace on the machine that uses it. Verify that Codex lists the new version as enabled and that a lookup from the returned installed path finds an affected entry. Keep credentials and private endpoint values out of the guide.
5. In the task handoff, identify the references updated and any runtime state that still needs verification. If the change leaves all documented facts and paths accurate, report the review.

Run these from the repository root. The first command checks the catalog. The last two refresh and verify the local installation after a guide change.

~~~powershell
python plugins/newsrec-context/skills/newsrec-guide/scripts/lookup.py --check-catalog
codex plugin add newsrec-context@newsrec-local --json
codex plugin list --marketplace newsrec-local --json
~~~
