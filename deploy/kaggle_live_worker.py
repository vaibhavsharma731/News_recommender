"""NewsRec live worker notebook source.

Paste these cells into a Kaggle notebook.  This worker intentionally exposes
only the embedding endpoint: live ranking remains PostgreSQL GIN/BM25 based.
Keep the final cell running while the Kaggle session is active.
"""
import hmac, os, subprocess, sys, threading, time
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
uvicorn.run(app, host="0.0.0.0", port=8000)
