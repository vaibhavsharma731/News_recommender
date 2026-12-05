# Connect the deployed frontend to the local database

The database selector switches between two complete API backends. It never sends a
PostgreSQL password to the browser.

- **AWS RDS** uses the FastAPI service deployed on Render.
- **Local database** uses FastAPI on this laptop, exposed through an HTTPS tunnel.

## Start the laptop backend

From PowerShell in the repository:

```powershell
.\start_local_backend.ps1
```

The script allows requests from the deployed Render site and starts the full API
with neural features enabled. The local `.env` or `DATABASE_URL` determines which
local PostgreSQL database it uses.

## Expose it securely

Install Cloudflare Tunnel, then run:

```powershell
cloudflared tunnel --url http://localhost:5000
```

Copy the generated `https://...trycloudflare.com` address. On the website, click
the database status badge, paste this address under **Local database**, and click
**Test and use Local**.

Quick-tunnel addresses change whenever the tunnel restarts. A named Cloudflare
tunnel with a fixed hostname avoids entering a new address each time.

When the laptop, FastAPI, PostgreSQL, or tunnel is off, the website reports the
local service as offline. Switching back to AWS RDS does not require the laptop.
