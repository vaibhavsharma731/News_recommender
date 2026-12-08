# Kaggle workers

`kaggle_v2_worker.ipynb` is the **precompute** worker. It serves embedding and
cross-encoder reranking and should be connected in Admin as **Precompute worker**.

`kaggle_live_worker.py` is the **live** worker source. Paste it into a Kaggle
notebook; it serves embeddings only. Live ranking remains the PostgreSQL
GIN/BM25 pipeline and should be connected as **Live worker**.

The backend accepts `PRECOMPUTE_MODEL_URL` and `LIVE_MODEL_URL`. The UI can set
both URLs independently. If either is absent, that pipeline falls back to the
legacy `REMOTE_MODEL_URL` or local CPU behavior.
