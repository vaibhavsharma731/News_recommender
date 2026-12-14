# NewsRec GPU notebooks

Choose CSV pickup limits independently for A and B (30 to 240 minutes, defaults 120 and 30). CPU checks keep 30 minutes. The full job view shows quota, per-device samples when available, heartbeat and phase durations. To receive a browser alert on observed CSV pickup, enable notifications before submitting and leave Computation open. Hidden tabs can delay alerts. Pickup precedes model loading. Computation shows the CSV deadline separately from the session limit. Kaggle supplies no GPU start ETA. Expiry blocks pickup. Check Active Events for any remaining queued session.

Choose one notebook from the row for your pipeline. Each file is self-contained.

| Pipeline | Kaggle | Google Colab | Laptop setting for the worker URL |
| --- | --- | --- | --- |
| Precomputation | [Kaggle](precomputation/kaggle_precomputation.ipynb) | [Colab](precomputation/colab_precomputation.ipynb) | `PRECOMPUTE_MODEL_URL` |
| Live pipeline | [Kaggle](live_pipeline/kaggle_live_worker.ipynb) | [Colab](live_pipeline/colab_live_worker.ipynb) | `LIVE_MODEL_URL` |
| **Live V2-C** | [Kaggle](live_v2c/kaggle_live_v2c.ipynb) | [Colab](live_v2c/colab_live_v2c.ipynb) | `NEWSREC_V2C_WORKER_URL` |

## Settings and notebook control

Unlock **System Settings** with `NEWSREC_ADMIN_TOKEN`. Choose where to run your CSV before starting any notebook.

- **Computation → Backend processing** runs the import on Render or the laptop. Choose a pipeline and database. If a remote model is needed, expand **Optional model worker** and click **Start model worker**. Wait for **Online** before starting the import.
- **Full Kaggle job** runs processing inside its own notebook. Leave the model worker stopped. Turn on **Master power** and open **Computation → Full Kaggle job**. Choose the pipeline there before selecting a CSV. **Full CSV job in Computation** opens that form from Settings.

The two Computation tabs keep independent pipeline and destination choices. The optional worker follows the backend pipeline. Switching Computation tabs preserves each choice. Links to a specific pipeline preselect it in the destination view. Expand **Notebook setup and Colab** for the private notebook and setup actions. Settings shows account usage, timings and Kaggle power. Turning power on leaves the GPU idle until a job or model worker starts.

The selected backend owns the run. **Open on laptop** opens the local server on port 5000 in a new tab. Check the database destination in Compute. Changing backend does not copy articles, checkpoints or secrets. V2-C is local by default. For model-only Live, switch off CPU mode on the backend before starting a GPU.

### Full CSV jobs on Kaggle

The Kaggle switch defaults off. Turning it on permits a run and consumes no GPU time by itself. With `NEWSREC_KAGGLE_JOBS=1`, both power switches and one active job per worker persist in the primary PostgreSQL database. Backends sharing that database share these switches. Use one controller and Kaggle account. Without this flag the switch only controls dashboard-managed model workers on the current API process.

1. Configure `NEWSREC_ADMIN_TOKEN`, `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` on the backend. Select a primary `DATABASE_URL` reachable by the API, then enable `NEWSREC_KAGGLE_JOBS=1` and restart. The API creates `public.newsrec_power`, `public.newsrec_runs` and `public.newsrec_payload` for A, their newsrec_b_ equivalents for B, and a shared newsrec_reservations table for article ID hashes. Check the selected backend and dataset before uploading. Use `NEWSREC_KAGGLE_V2C=1` only to authorize remote builds of the separate V2-C corpus. This does not enable the V2-C reader on a hosted server.
2. Reserve the three private NewsRec notebooks and an additional private NewsRec Live V2C B notebook for this controller. The first B check or run creates its notebook. Use **Save setup copy** only if a notebook does not exist. For managed direct V2-C or the HTTPS relay, skip the manual secrets and grants below. For direct jobs, the database must allow connections from Kaggle. For manual direct access, grant each notebook the Kaggle secret `NEWSREC_KAGGLE_DATABASE_URL`, a dedicated PostgreSQL login for the same hostname, port and database as the backend. For split precomputation, also grant `NEWSREC_KAGGLE_CACHED_DATABASE_URL` matching the backend's `NEWSREC_CACHED_DATABASE_URL`. The notebook forces TLS hostname and certificate checks and downloads the AWS trust bundle for RDS hosts. Keep access restricted, avoid opening RDS to the internet and use model-only mode if no permitted network path exists.
3. For direct jobs, use a dedicated database role with access to read power, read/update runs, read/delete staged payloads, read the registry and perform the selected pipeline's data and schema operations. Test on a disposable database first. Limit notebook editors to trusted operators. Never put secrets in source, CSVs or logs. A full run generates its own internal worker token.
4. In **System Settings** turn on Kaggle **Master power**. In **Computation → Full Kaggle job** choose the pipeline, destination, batch size and time limit, then a UTF-8 CSV and **Run on Kaggle**. V2-C uses its own corpus. The backend validates and stages the upload in PostgreSQL. Kaggle checks the CSV digest and handles cleaning and model inference. Direct jobs remove the staged input on download and write results to PostgreSQL. Use the V2-C route selected by your operator below. There is no per-batch model tunnel. The notebook exits after one job.
5. Watch phase, article and batch counters, pause, resume and stop in **Computation**. In Settings, **Submitted** records admission to staging, **Startup** includes staging, scheduling and model loading, **Compute** includes any pauses, and **Total elapsed** runs through detected session closure. Browser upload time before staging is separate. The provider status can lag. A paused job still uses GPU and requests a stop after two minutes. Committed Live batches survive a stop. Uncommitted work can roll back. Notebook-local inference caches are temporary.
6. **Off** blocks uploads and starts until power is enabled again. It invalidates in-flight uploads, withdraws pending work and requests shutdown of all managed Kaggle sessions. It leaves Colab and manually started sessions alone. The active worker polls about every two seconds and allows up to 15 seconds for stopping during compute. Provider queueing, package installation, network stalls and session release can take longer. For a stopped run, **Cancel v… on Kaggle** opens its notebook. In **Active Events** at the lower left, cancel only the matching version. Use **Check release** in Computation to check that version immediately. A stop request blocks the job even if Kaggle still lists it as queued. The version lookup can omit the session ID needed for provider cancellation. New managed V2-C notebooks check permission before installing dependencies. If submission returned no version, manually confirm only after verifying the session ended. Reopen Settings after an API restart to resume status checks. Never treat a lost connection as a free GPU.

### Run two V2-C files against one corpus

Use one controller and one Kaggle account. [Kaggle’s terms](https://www.kaggle.com/terms) restrict multiple accounts, shared logins and commercial use. [Concurrent batches](https://www.kaggle.com/docs/efficient-gpu-usage) share one quota and can still queue. Use an authorized compute service for commercial workloads.

1. Enable NEWSREC_KAGGLE_JOBS, NEWSREC_KAGGLE_V2C and NEWSREC_V2C_ENABLED with value 1. Configure managed direct or the V2-C relay and provide a public HTTPS API origin in NEWSREC_DASHBOARD_URL or RENDER_EXTERNAL_URL. Both workers can send results through Render. Install the two dedicated writers below for direct RDS access on both. Only the controller needs AWS permissions.
2. In **System settings → Kaggle**, enable **Worker A** and **Worker B** independently. Master On enables A. Master Off shuts down both. Turning on a switch never submits a job. Each worker has its own database check, provider state and stop control.
3. In **Computation → Full Kaggle job**, select Live V2-C on A. B is dedicated to V2-C. Select **Kaggle → RDS** for direct publication or **Kaggle → Render → RDS** for the HTTPS relay on each worker. Select the same destination on both, then upload different files with unique, non-overlapping article IDs. Choose batch and time limits separately. Run the CPU checks first when setting up a new destination. Each check occupies its worker until Kaggle releases it.
4. Both notebooks can run inference concurrently. Each publishes its own file in a separate transaction. A waiting publisher checks for cancellation and times out after 15 minutes. The first file can become visible while the other is still processing. Publication includes rebuilding groups over the committed corpus. Overlapping uploads are rejected until the earlier job releases its reservation.
5. Either managed direct job can recover durable 10,000-row inference checkpoints when enabled. Resubmit a failed relay job from the start. On the relay route large outputs pass through the controller and can add database, network and memory load. Give each job time for queueing and publication.

### Check V2-C access before using a GPU

Enable `NEWSREC_V2C_ENABLED=1`, `NEWSREC_KAGGLE_JOBS=1` and `NEWSREC_KAGGLE_V2C=1` on the hosted API. In System Settings, create a named V2-C database or prepare the original index. Choose the same destination for the CPU check, CSV and evaluation. The original ID `v2c` uses schema `live_pipline_v2`. Each new ID uses `live_pipline_v2_<id>` on the primary database. Managed direct jobs get access to the selected V2-C schema. For manual database secrets, apply the corresponding table permissions to the chosen schema. This keeps schema and index creation with the owner. An empty corpus stays unpublished until the first successful CSV build.

For either route, turn on **Master power**, then choose **Computation → Full Kaggle job → Live V2-C → destination database → Check database**. This CPU-only session verifies the selected database path. Wait for it to close, select a CSV and click **Run on Kaggle**. The check skips GPU allocation and model loading.

**Managed direct RDS** uses `NEWSREC_KAGGLE_V2C_DIRECT=1`. The notebook fetches its IPv4 from AWS Check IP. It exchanges its single-use job key over HTTPS for a temporary PostgreSQL login. Render never passes its own password to Kaggle. The notebook verifies the RDS certificate and hostname, downloads the CSV from the queue and writes the articles and groups directly to PostgreSQL.

- Set a trusted `NEWSREC_DASHBOARD_URL` or use `RENDER_EXTERNAL_URL`. Use a private notebook with trusted editors. Its generated version contains the single-use job key. Keep the account token private.
- Set `NEWSREC_RDS_INSTANCE_ID` and `NEWSREC_AWS_REGION` to the primary RDS target. The primary URL must use the instance hostname. This path requires an already reachable public RDS endpoint. Keep backend rules in their original group.
- Attach a separate empty security group to that instance alone and set `NEWSREC_KAGGLE_V2C_SG` to its ID. Give the backend AWS identity `rds:DescribeDBInstances` and scope `ec2:AuthorizeSecurityGroupIngress` and `ec2:RevokeSecurityGroupIngress` to the dedicated group ARN. The app allows only the database TCP port from one reported public IPv4 /32. This is a shared cloud address. Database authentication and TLS remain essential.
- After queue initialization, run [setup_v2c_writer.sql](rds/setup_v2c_writer.sql) once as the primary database owner in one transaction, e.g. `psql -X -v ON_ERROR_STOP=1 -1 -f deploy/rds/setup_v2c_writer.sql` using a verified TLS connection to the primary. First verify that the owner of `public.newsrec_runs` is the intended backend account. The script creates a disabled writer with a database-specific suffix. Only the queue owner receives permission to call the restricted password function. The backend needs grant rights on its queue and corpus, with no CREATEROLE requirement. It rotates the writer password for each job and sets an expiry at the job deadline. A uses this login and shares a queue with other pipelines.
- For B, verify the owner of `public.newsrec_b_runs`. Run [worker_b.py](rds/worker_b.py) to produce the corresponding owner migration. Apply its SQL in a single transaction with the same verified connection, for example `python deploy/rds/worker_b.py | psql -X -v ON_ERROR_STOP=1 -1`. This creates an independent disabled login and `newsrec_v2c_admin.rotate_writer_b`. B defaults to the relay until the function is available to the backend. Check that PUBLIC has no unintended privileges.
- Stop, Off and normal release disable that worker’s login and terminate its database sessions. Workers on a shared IP keep one network rule until the last one releases it. A background check retries cleanup on startup and every 30 seconds while enabled. AWS rules have no built-in expiry. If the API is offline at shutdown, check the dedicated group for a remaining rule and remove it before disabling managed access. If Kaggle changes its network address mid-session, close the job and retry. Never widen the range.

**Recovery for managed direct jobs.** With `NEWSREC_KAGGLE_V2C_CHECKPOINTS=1` (the managed direct default), Render prepares `build_checkpoints` in the selected V2-C schema and gives the temporary writer read, insert and delete access there. **Check database** verifies those grants. Each 10,000 input rows and the final partial block trigger a background save of changed articles, embeddings and entity evidence. The GPU batch size stays independent. Only **checkpointed** rows are confirmed recoverable. A sudden shutdown can lose the current block and any write still in flight.

To recover, submit the **same CSV bytes** to the **same V2-C database** within seven days. Matching blocks can skip inference even when the GPU batch size changes. A different model recipe or changed set of pending articles forces recomputation. The worker publishes in PostgreSQL and reruns grouping and index checks. Publication clears those checkpoints in the same transaction. A rollback leaves them available. Checkpoints do not count toward System settings article totals. Budget RDS storage for unfinished jobs. The next protected build on that database removes blocks aged seven days or more. Stop and power off revoke access while preserving committed blocks. Set the flag to `0` to use notebook-local staging for future jobs.

**HTTPS relay for A or B** is selectable alongside managed direct. For relay-only deployments set `NEWSREC_KAGGLE_V2C_RELAY=1` with managed direct off and keep RDS restricted to the backend. The private notebook connects over HTTPS using a job key. Both switches default to off. Automatic selection prefers managed direct when available on that worker.

Kaggle downloads 1 MiB CSV chunks, checks for unchanged articles, and returns results in blocks up to 8 MiB. The API validates the digest and publishes the articles, event groups and ready state in one database transaction. The CSV and compressed results temporarily occupy primary database space. Allow time for transfers and grouping, especially on large corpora. Pause is available during inference. Stop or Off before the final commit invalidates the run and rolls back publication. Retry the same file after a failure. An expired key cannot resume an old job.

**Manual direct V2-C** applies when both switches are off. It requires an approved network route from Kaggle to PostgreSQL. Use a dedicated login for the primary database. The following grants assume an existing role called `newsrec_v2c_writer`, a database named `newsrec` and a backend that has already initialized the queue and corpus. Substitute the actual identifiers. The power row lock requires an update privilege on one column. Limit access to trusted operators since the queue is shared.

```sql
GRANT CONNECT, TEMPORARY ON DATABASE newsrec TO newsrec_v2c_writer;
GRANT USAGE ON SCHEMA public, live_pipline_v2 TO newsrec_v2c_writer;
GRANT SELECT, UPDATE (changed) ON public.newsrec_power TO newsrec_v2c_writer;
GRANT SELECT, UPDATE ON public.newsrec_runs, live_pipline_v2.state TO newsrec_v2c_writer;
GRANT SELECT, DELETE ON public.newsrec_payload TO newsrec_v2c_writer;
GRANT SELECT, INSERT, UPDATE ON live_pipline_v2.articles TO newsrec_v2c_writer;
GRANT SELECT, INSERT, DELETE ON live_pipline_v2.postings TO newsrec_v2c_writer;
```

In the private V2-C notebook’s Secrets, enable `NEWSREC_KAGGLE_DATABASE_URL` with the dedicated login's PostgreSQL URL. Use the same primary host, port and database as the backend. Keep the value out of the notebook source. In Settings turn on master power, then choose **Computation → Full Kaggle job → Live V2-C → destination database → Check database**. This starts a private, CPU-only session with a ten-minute limit. It checks the secret, TLS, queue claim, target identity, compatible index and writer grants. It writes a check record in the queue and never uploads a CSV, loads models or publishes articles. Wait for session closure, then run the CSV. The result describes that check only. It cannot verify GPU allocation, model downloads or the contents of a future file.

If the check fails before claiming the run, the dashboard matches known startup errors without showing raw logs. Open the private notebook for additional diagnostics. A failed session can still appear in history after master power is off. For full jobs, skip the model-only Start button and `WORKER_TOKEN`.

### Kaggle setup for model-only runs

1. Set `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` from [Kaggle account settings](https://www.kaggle.com/settings) on each backend that will launch notebooks. Use the API token, keep it out of browser storage and notebooks, and enable GPU and Internet access on the account. Set a strong `REMOTE_MODEL_TOKEN` distinct from the admin token. Restart the API with one worker.
2. Select the pipeline in **Computation → Backend processing → Optional model worker**. Expand **Notebook setup and Colab**. If its private NewsRec notebook already exists, skip **Save setup copy**. Otherwise use that button once to create the notebook. Reserve the three names `newsrec-precomputation`, `newsrec-live` and `newsrec-live-v2c` for this app. Check for existing work under those names first. Open **Private notebook** and grant it access to a Kaggle Secret named `WORKER_TOKEN` with the exact value of `REMOTE_MODEL_TOKEN`. Repeat for each pipeline you plan to run.
3. Select the pipeline and click **Start model worker**. This enables master power if needed. The defaults are one hour and automatic stop after the job. Wait for any previous full job to release its session first. The server submits the packaged notebook as a new private version and requests T4 hardware. The allowance shows account-wide used, reserved and available GPU hours and the reset in browser local time when the [Kaggle SDK](https://pypi.org/project/kagglesdk/) returns it. The server caches quota for 60 seconds. Scheduling and hardware availability depend on Kaggle.
4. When the header shows the selected pipeline as **Online**, select a destination database and start the import. A reachable HTTPS API origin in `NEWSREC_DASHBOARD_URL` (defaults to `RENDER_EXTERNAL_URL`) enables direct registration. A laptop without such an origin uses the private Kaggle run logs. Both paths verify the worker's identity before sending the worker token. If startup stalls, check the notebook and its secret access. Cancel queued or unreachable runs in Kaggle.

### Direct Colab to RDS for Live V2-C

For a full Live V2-C CSV on Colab, enable Worker A under Kaggle power on Render. This enables admission without launching Kaggle. In Computation choose Full job, Worker A, Live V2-C, destination and Colab to RDS. Choose batch 64 or smaller and a pickup window long enough for setup. Upload the CSV and prepare the notebook. Download it and copy the private code before refreshing. In Colab use File > Upload notebook, choose a GPU runtime (T4 if offered), run all and enter the code in the hidden prompt. Keep the session open. The generated notebook checks CUDA and runs one import with embedding and entity defaults of 32 and 8. It needs managed direct access and a reachable HTTPS controller. The controller issues temporary RDS access for the runtime IPv4. No user-supplied AWS password, model URL or tunnel is needed.

Monitor progress in Computation. Revoke access if the code is lost or setup fails, then prepare a new upload. A missed pickup, lost heartbeat after three minutes or session timeout triggers cleanup. Revoke access cannot release a Colab GPU. Disconnect and delete the runtime in Colab after finishing or stopping. For checkpoint recovery reuse the same CSV and dataset. The standalone example and paired model worker are separate workflows.

### Colab setup

**Download notebook** runs a standalone example. For **Pair & download**, use a Linux x86-64 runtime you control with GPU access, permission to run a tunnel, and a reachable HTTPS API origin as above. Supply `WORKER_TOKEN` privately on that runtime. Open the paired file in Colab and run its cells. It contains a one-time pairing identifier and starts the worker automatically. The running worker sends its URL to the dashboard. You only need to paste a worker URL when connecting manually. Keep it private. End the runtime yourself after stopping the worker. [Managed Colab has dynamic limits and restricts remote workers](https://research.google.com/colaboratory/faq.html). The dashboard cannot start a consumer Colab runtime or retrieve a reliable GPU balance or reset time.

### Model-only job controls and recovery

- **Pause** takes effect at the next batch boundary. The notebook can still consume GPU time. **Resume** within two minutes to continue. Longer pauses trigger a stop to limit database lock time. Controls apply to all active jobs in the selected pipeline.
- **Save & stop** requests an interruption and shutdown of the paired worker after the last job exits. Completed Live batches stay in PostgreSQL where committed. Precomputation and V2-C can reuse matching remote inference batches. Restart the same input with the same ordering, model settings and batch size. In-progress requests may finish first. A final commit already underway can complete.
- **Stop worker** is for an idle paired worker. **Stop worker after job** defaults on. During startup, stop takes effect once a worker connects. Check the provider directly to confirm release. Session monitoring lives in one API process. After an API restart or tracking expiry, check the provider for an orphaned run.
- Checkpoints under `data/cache/compute` contain vectors, scores and potentially sensitive entities. Keep the directory private. Entries expire after seven days, with cleanup on writes and a soft 1 GiB limit per pipeline. Set `NEWSREC_CHECKPOINT_DIR` for a different disk or `NEWSREC_CHECKPOINTS=0` to disable reads and writes. Ephemeral storage can disappear on redeploy. See [performance measurements](../docs/PRECOMPUTE_PERFORMANCE.md).

## Run a notebook

- **Kaggle** — Import the file into a private notebook. Enable Internet and GPU, grant access to the `WORKER_TOKEN` secret and run all cells. Keep the worker running until the build finishes.
- **Colab** — Upload the file and choose a GPU if available. Run all cells to process an editable example batch in the notebook. Precomputation returns embeddings and pair scores. Both Live versions return article IDs, embeddings and entities. The default example leaves the HTTP server off.
- **Colab with the dashboard** — Use a Linux x86-64 runtime you control that allows Cloudflare tunnels. Set `WORKER_TOKEN` in the environment or grant access in Colab Secrets. Enable `START_WORKER` in the last cell and run that cell. Leave it off on free managed Colab because [Google restricts remote workers](https://research.google.com/colaboratory/faq.html).

For a manual dashboard connection, set the laptop's `REMOTE_MODEL_TOKEN` to the same secret. Put the printed HTTPS URL in the matching setting above and restart the API. Precomputation also recognizes `REMOTE_MODEL_URL` as a fallback. Use approved text only. Keep database credentials on the laptop.

## Live V2-C

Use **Computation → Backend processing → Live V2-C** on the laptop. The dedicated URL preserves the existing Live connection. The shared Live URL works as a fallback only if it points to a V2-C worker. This worker advertises `v2c_version=1`, requires authentication and returns ordered article IDs. See [build steps and exposure limits](../docs/LIVE_V2C.md).

## Maintaining the notebooks

Edit the Precomputation Kaggle notebook directly. For Live, keep the Kaggle code cell identical to [the shared worker source](kaggle_live_worker.py). Run these commands from the project root after changing a worker. The first generates the Kaggle V2-C worker from the shared source. The second regenerates all Colab copies using the corresponding Kaggle model code.

```powershell
python deploy/build_kaggle_v2c.py
python deploy/build_colab.py
python -m pytest -q tests/test_deploy_notebooks.py tests/test_live_process_contract.py tests/test_v2c_studio.py::test_notebook_matches_live_source
```

## Precomputation

Connect the URL in Admin as **Precompute worker**. The Kaggle notebook prints
`REMOTE_MODEL_URL`. Copy the URL into `PRECOMPUTE_MODEL_URL` on the laptop.
The worker serves embeddings and cross-encoder reranking. On a T4x2
runtime it runs an independent embedder+reranker replica per GPU with separate
execution queues, accepts rerank requests up to 1024 pairs with a separate GPU
microbatch, and exposes per-GPU utilization/VRAM/timing on the authenticated
`/stats` endpoint. FP16 is kept only when its consistency check passes, OOM
halves the microbatch automatically, and a single-GPU or CPU runtime falls back
to one replica. See [Precompute performance](../docs/PRECOMPUTE_PERFORMANCE.md) for the measured results.

## Live pipeline

The live worker serves BGE embeddings and GLiNER entity extraction. Live
ranking itself stays in PostgreSQL (GIN/BM25 + bounded vector retrieval), so
the worker never ranks and never loads the experimental XGBoost artifact.

### T4x2 setup

1. New Kaggle notebook, **Accelerator: GPU T4 x2**, Internet **on**.
2. Add a secret `WORKER_TOKEN` (Kaggle → Add-ons → Secrets) and paste the same
   value into the backend environment as `REMOTE_MODEL_TOKEN`. Requests without
   the `X-Worker-Token` header are rejected with 401. `/health` stays open for
   liveness.
3. Import [the Live Kaggle notebook](live_pipeline/kaggle_live_worker.ipynb)
   and run all cells. The last cell starts the tunnel and prints the public URL.
4. In Admin, connect that URL as **Live worker**.

Device layout is automatic:

| Runtime | BGE | GLiNER |
| --- | --- | --- |
| T4 x2 | `cuda:0` | `cuda:1` |
| T4 x1 | `cuda:0` | `cuda:0` (serialised, shared lock) |
| CPU | `cpu` | `cpu` (serialised) |

With two GPUs the `/process` endpoint runs embedding and extraction
concurrently on separate devices; with one GPU they are serialised by a lock.
Mixed precision is opt-in (`WORKER_FP16=1`) and only enabled after an
embedding-consistency check passes. OOM errors automatically halve the batch
and retry.

### Endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | open | liveness, devices, models, VRAM summary |
| `POST /embed` | token | BGE embeddings (unchanged contract) |
| `POST /extract_entities` | token | GLiNER extraction (ingestion only) |
| `POST /process` | token | combined embed + extract |
| `GET /stats` | token | request/batch counters, OOM and retry counts |
| `GET /diagnostics` | token | per-device VRAM, benchmark history |
| `POST /benchmark` | token | BGE 64/128/256 and GLiNER 16/32/64/128 sweep |
| `POST /cancel` / `/reset_cancel` | token | cooperative cancellation for a running batch |

Run the benchmark once after startup and choose the batch sizes it reports as
fastest for your text lengths; the defaults are conservative, not tuned.

### Ingestion options the worker honors

- `WORKER_EMBED_BATCH` (default 128), `WORKER_ENTITY_BATCH` (default 32)
- `WORKER_MAX_TEXTS` (default 512) request cap
- `WORKER_MAX_CONCURRENT` (default 2) bounded request concurrency
- `WORKER_FP16=1` to allow the consistency-checked fp16 path

The backend uses persistent HTTP sessions with bounded concurrency, retries
with backoff, and never logs credentials or full request bodies.

### Backend environment variables (Live vs Precompute)

- `NEWSREC_LIVE_HTTP_BATCH` (default `64`): Articles per HTTP `/process` or `/extract_entities` request (benchmark `32`, `64`, `128`, `256`).
- `NEWSREC_ENTITY_MICROBATCH` (default `32`): GLiNER GPU microbatch inside the worker.
- `NEWSREC_LIVE_ENTITY_CPU_FALLBACK` (default `0`): Keep `0` in production so worker downtime pauses/marks batches for resumption instead of moving thousands of articles onto Render CPU.
- `NEWSREC_LIVE_BM25` (default `0`): Set `1` if testing Level 2 experimental ranker (required for corpus BM25/IDF parity).

### Render CPU for live inference

On a Render instance sized to hold BGE and GLiNER in memory together, set
`NEWSREC_LIVE_BACKEND=cpu`, use `bash deploy/install-render.sh` as the build
command, and rebuild. This installs CPU PyTorch and the live model dependencies.
The live pipeline ignores saved tunnel URLs in this mode. Precompute retains
its own worker. Leave the variable unset on the local server to use its saved
Live Kaggle URL. The default free Render blueprint keeps remote inference.
