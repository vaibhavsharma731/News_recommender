# How to run News Recommender locally

Local mode uses PostgreSQL and FastAPI on this laptop. The deployed Render page
reaches the laptop through an HTTPS Cloudflare tunnel.

## Before starting

1. Turn on PostgreSQL and confirm the `news_recommender` database is available.
2. Open PowerShell in this repository:

   ```powershell
   cd "D:\indian express\Recommendation system\news recommender base"
   ```

## Start the local backend

Open the first PowerShell window and run:

```powershell
.\start_local_backend.ps1
```

Keep this window open. It runs the full FastAPI application on
`http://localhost:5000` and connects using the local `.env` PostgreSQL settings.

## Start the secure tunnel

Open a second PowerShell window and run:

```powershell
cloudflared tunnel --url http://localhost:5000
```

Keep this window open too. Copy the generated address, for example:

```text
https://random-name.trycloudflare.com
```

## Select Local on the deployed website

1. Open the deployed website.
2. Open **Admin Control**.
3. Click **Switch AWS / Local**.
4. Paste the Cloudflare HTTPS address.
5. Click **Test and use Local**.

The page reloads using only the laptop backend. Dataset selectors then show the
schemas registered in the laptop PostgreSQL database, not the AWS RDS registry.

## Return to AWS

Open **Admin Control**, click **Switch AWS / Local**, then select **AWS RDS**.
The page reloads using the Render backend and RDS datasets. The laptop and tunnel
can then be stopped.

## Kaggle GPU worker

Paste the current Kaggle/Cloudflare worker URL into **Admin Control → Kaggle model
worker**. A healthy worker must provide compatible `/health`, `/embed`, and
`/rerank` endpoints. Kaggle sessions and quick-tunnel URLs stop or change, so
check the displayed GPU status before ingestion or precomputation.

## What must remain running

Local mode works only while all four are online:

- The laptop
- PostgreSQL
- `start_local_backend.ps1`
- The Cloudflare tunnel

If any one stops, Local mode reports offline. Switch the website back to AWS RDS.
