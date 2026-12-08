"""NewsRec live worker notebook source.

Paste these cells into a Kaggle notebook.  This worker intentionally exposes
only the embedding endpoint: live ranking remains PostgreSQL GIN/BM25 based.
Keep the final cell running while the Kaggle session is active.
"""
import hmac, os, queue, re, subprocess, sys, threading, time, urllib.request
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "fastapi", "uvicorn", "sentence-transformers"])
import numpy as np, torch, uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
TOKEN = os.getenv("WORKER_TOKEN", "")
try:
    from kaggle_secrets import UserSecretsClient
    TOKEN = TOKEN or (UserSecretsClient().get_secret("WORKER_TOKEN") or "")
except Exception:
    pass
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(MODEL, revision=REVISION, device=DEVICE)
model.max_seq_length = 256
app = FastAPI(title="NewsRec Live Embedding Worker")
class EmbedRequest(BaseModel): texts: list[str]
def auth(value):
    if TOKEN and (not value or not hmac.compare_digest(value, TOKEN)):
        raise HTTPException(401, "Invalid X-Worker-Token")
@app.get("/health")
def health(): return {"status":"ok", "worker_role":"live", "device":DEVICE, "embed_model":MODEL, "embed_revision":REVISION, "embed_dim":384}
@app.post("/embed")
def embed(req: EmbedRequest, x_worker_token: str | None = Header(None)):
    auth(x_worker_token)
    with torch.inference_mode():
        vectors = model.encode(req.texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return {"vectors": np.asarray(vectors, dtype=np.float32).tolist(), "device": DEVICE}
threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning"), daemon=True).start()
for _ in range(30):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
            if response.status == 200:
                break
    except Exception:
        time.sleep(0.5)
else:
    raise RuntimeError("Live worker failed to start")

cloudflared = "/usr/local/bin/cloudflared"
if not os.path.exists(cloudflared):
    subprocess.check_call(["wget", "-q", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-O", cloudflared])
    os.chmod(cloudflared, 0o755)
url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
try:
    while True:
        proc = subprocess.Popen([cloudflared, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines = queue.Queue()
        def drain():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=drain, daemon=True).start()
        last_beat = time.monotonic()
        tunnel_url = None
        while True:
            try:
                line = lines.get(timeout=5)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line and tunnel_url is None:
                match = url_pattern.search(line)
                if match:
                    tunnel_url = match.group(0)
                    print(f"LIVE_MODEL_URL={tunnel_url}", flush=True)
            if time.monotonic() - last_beat >= 60:
                print(f"[Live worker] {tunnel_url or 'connecting'}", flush=True)
                last_beat = time.monotonic()
        proc.terminate()
        time.sleep(3)
except KeyboardInterrupt:
    proc.terminate()
    print("Live worker stopped.", flush=True)
