# Put NewsRec on AWS RDS + Render

This is the small, safe deployment: AWS stores both the cached and live dataset
schemas, while one Render service serves the frontend and the model-free API.

```text
Browser -> Render (HTML + FastAPI) -> AWS RDS PostgreSQL + pgvector
```

The deployment does **not** create embeddings or recompute recommendations. Do
that locally, then copy the completed PostgreSQL database to RDS.

## Before you start

You need:

1. An AWS account with Free Tier credits.
2. A Render account connected to this GitHub repository.
3. PostgreSQL command-line tools (`psql`, `pg_dump`, and `pg_restore`) on your PC.
4. The local PostgreSQL database containing both registered datasets.

Never put a database password in GitHub, a source file, or a screenshot.

## Part 1: Create the empty RDS database

1. Open **AWS Console -> RDS -> Databases -> Create database**.
2. Choose **Standard create**.
3. Choose **PostgreSQL** and a current PostgreSQL 16 or 17 release.
4. Choose the Free Tier/burstable micro template available to your account.
5. Set the DB identifier to `newsrec-demo`.
6. Set the initial database name to `news_recommender`.
7. Create a master username and ask AWS to generate a strong password. Save it in
   a password manager.
8. Choose **Single-AZ**, `gp3`, and 20 GB storage. Disable storage autoscaling for
   the demo so it cannot silently grow beyond the intended limit.
9. Choose the Mumbai region if available to the account.
10. Set **Public access: Yes** because Render is outside the AWS VPC. Access will
    still be restricted by the RDS security group.
11. Create the database and wait until its status is **Available**.
12. Copy the RDS endpoint from the Connectivity page. Do not include `:5432` when
    AWS asks for a hostname.

## Part 2: Make the first Render service

We create Render now so it tells us which outbound IP ranges RDS should trust.

1. Open Render and choose **New -> Blueprint**.
2. Connect this GitHub repository.
3. Render finds `render.yaml` and creates `newsrec-viewer` in Singapore.
4. For the first `DATABASE_URL`, enter a temporary value such as
   `postgresql://invalid:invalid@127.0.0.1/invalid`. The health endpoint can start
   while the real database is being prepared.
5. Open the new service, choose **Connect -> Outbound**, and copy every displayed
   CIDR range. CIDR values look like `203.0.113.0/24`.

## Part 3: Lock RDS to your PC and Render

1. In AWS, open the RDS database's attached VPC security group.
2. Edit **Inbound rules**.
3. Add one PostgreSQL/TCP 5432 rule for **My IP**. This temporarily lets your PC
   upload the database.
4. Add one PostgreSQL/TCP 5432 rule for each Render outbound CIDR copied above.
5. Do **not** add `0.0.0.0/0`.

## Part 4: Copy the whole local database

The full dump contains `public.datasets` plus every isolated cached/live schema.
The example writes the dump to Windows' temporary directory, outside this Git
repository.

First run the safety check. It requires registered, populated datasets,
complete embeddings, matching Live search rows and sufficient cached
recommendation and candidate totals. The cached checks use aggregate counts.

```powershell
psql -h localhost -p 5432 -U postgres -d news_recommender -f deploy/rds/preflight.sql
```

The default Live article pipeline uses stored GLiNER entities. Run the
stricter check below for this configuration. Backfill incomplete rows before
export. The serving defaults are `NEWSREC_LIVE_ENTITY_RANK=1`,
`NEWSREC_LIVE_BM25=0` and `NEWSREC_L2_ENABLED=0`. Check the target service
for existing environment overrides.
Use the version configured on the laptop for the new import. Every Live
dataset must have that version, successful extraction states and matching
entity counts. A successful extraction with zero entities is valid.

```powershell
$entityVersion = .\venv\Scripts\python.exe -c "import config; print(config.ENTITY_EXTRACTION_VERSION)"
psql -h localhost -p 5432 -U postgres -d news_recommender -v "live_entity_version=$entityVersion" -f deploy/rds/preflight.sql
if ($LASTEXITCODE -ne 0) { throw 'Database preflight failed' }
```

Wait for `RDS export preflight passed.` before exporting. Keep ingestion
paused through the dump and repeat the same check on the restored copy
before directing traffic to it. See [Live ranking and evaluation](docs/LIVE_ENTITY_L2.md)
for the separate relevance and performance checks.

Open PowerShell and run:

```powershell
$dump = Join-Path $env:TEMP "newsrec-rds.dump"
pg_dump -Fc -h localhost -p 5432 -U postgres -d news_recommender -f $dump
```

Now restore it. Replace the endpoint and master username with the values from AWS:

```powershell
$rds = "YOUR_RDS_ENDPOINT"
pg_restore --no-owner --no-acl --exit-on-error -h $rds -p 5432 -U YOUR_MASTER_USER -d news_recommender $dump
```

`pg_restore` can take a while for the 505k live articles and HNSW/GIN indexes. Let
it finish. If it reports that `vector` is unavailable, connect as the RDS master,
run `CREATE EXTENSION IF NOT EXISTS vector;`, and retry into a fresh empty database.

Check that both datasets arrived:

```powershell
psql -h $rds -p 5432 -U YOUR_MASTER_USER -d news_recommender -c "SELECT id, pipeline_type, schema_name FROM public.datasets;"
```

## Part 5: Create the safe read-only login

Generate a long random password and run the included grant file:

```powershell
$readerPassword = Read-Host "New read-only database password"
psql -h $rds -p 5432 -U YOUR_MASTER_USER -d news_recommender -v reader_password="$readerPassword" -f deploy/rds/create_reader.sql
```

The public Render service must use `newsrec_reader`, never the RDS master account.

## Part 6: Connect Render to RDS

1. Open **Render -> newsrec-viewer -> Environment**.
2. Replace `DATABASE_URL` with the following, using the reader password and RDS
   endpoint:

   ```text
   postgresql+psycopg2://newsrec_reader:URL_ENCODED_PASSWORD@YOUR_RDS_ENDPOINT:5432/news_recommender?sslmode=require
   ```

3. If the password contains characters such as `@`, `/`, `#`, `?`, or `:`, URL
   encode it before putting it in the connection URL.
4. Save and deploy the latest commit.
5. Open `https://YOUR_RENDER_NAME.onrender.com/api/status`.
6. Open `https://YOUR_RENDER_NAME.onrender.com/` and try one cached and one live
   article recommendation.

The first visit after 15 idle minutes can be slow because a free Render service
sleeps. The full 505k-row live index can also have cold RDS reads on a micro DB.

## Part 7: Close the temporary door

After the restore works:

1. Return to the RDS security group's inbound rules.
2. Delete the temporary **My IP** rule.
3. Leave only the Render outbound CIDR ranges.
4. In AWS Billing, create a small budget alert so credit usage is visible.

## What the public deployment blocks

Render starts `api.production_server:app`. It keeps article browsing, datasets,
saved recommendations, live related-article retrieval, monitoring reads, and the
frontend. It removes CSV uploads, database clearing, dataset create/clone/delete,
model activation, job cancellation, manual article insertion, and monitoring
cleanup.

The RDS login is also read-only, providing a second safety layer.

## Updating the demo later

1. Run ingestion, embeddings, and cached precomputation locally.
2. Make a fresh database dump.
3. Restore it to a new empty RDS database or during a planned maintenance window.
4. Re-run `deploy/rds/create_reader.sql` after restoring new dataset schemas.
5. Never upload `.env`, database dumps, CSV datasets, or model caches to GitHub.
# Optional split storage for precomputed and live datasets

Keep `DATABASE_URL` on the live PostgreSQL database. Set
`NEWSREC_CACHED_DATABASE_URL` to a dedicated Supabase Free project to route new
precomputed datasets there. Leave it unset for the existing single-database setup.

1. Create a Supabase Free project, disable the Data API for this backend-only
   project, and enable the `vector` extension. NewsRec creates its own dataset
   schemas and shared registry tables.
2. Open **Connect → Session pooler**. Use port 5432, the database password
   (URL-encoded if needed), and `sslmode=require`. Save the URI as a secret in
   the Render service’s Environment settings. Deploy and open **System settings
   → Database storage** to verify the connection and used bytes. The Supabase
   meter compares the entire database with the Free plan allowance.
3. Create a precomputed dataset in the editor. The returned dataset ID begins
   with `sb:` and polling, ingestion, and reader requests use that ID.
   Live datasets continue to use the primary connection. Existing RDS datasets
   keep their IDs and data. A cross-store clone copies articles and optional
   vectors. Run precomputation on the destination to generate its results.
4. To use your laptop for live datasets during an RDS stop, configure its
   primary database locally and set the same Supabase session-pooler URI on the
   laptop. Start the updated backend, select it once under **Change connection**,
   and return to the cloud profile. **Stop RDS** then checks the saved laptop
   backend and switches this browser if its cached store matches. The laptop
   serves its own live articles. Switch back to the cloud profile to control RDS.

AWS can restart a stopped instance after seven days and continues billing for
retained storage. Supabase Free can pause after a week of inactivity.
See [RDS stop behavior](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/USER_StopInstance.html),
[Supabase pricing](https://supabase.com/pricing), and
[Supabase connection modes](https://supabase.com/docs/guides/database/connecting-to-postgres).
