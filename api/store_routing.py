"""Select the physical database before opening a session, including on worker threads."""
from fastapi import Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from db import connection


def refresh_default_store():
    """The compatibility alias always belongs to the cached database in split mode."""
    return "cached"


def dataset_store(dataset):
    key = (dataset or "default").strip()
    if key == "default":
        return "cached"
    return "cached" if key.startswith(("sb:", "ds_sb_")) else "live"


async def bind_database(request: Request, call_next):
    path = request.url.path.rstrip("/")
    if connection.cached_engine is None or not path.startswith("/api/"):
        return await call_next(request)
    query = request.query_params
    dataset = query.get("dataset") or query.get("dataset_id")
    store = "live"
    parts = path.split("/")
    if path.startswith("/api/datasets/"):
        dataset = parts[3]
    json_routes = {"/api/recommend", "/api/datasets", "/api/db/preprocess-live",
                   "/api/db/articles/manual", "/api/db/articles/manual-live"}
    payload = {}
    if request.method == "POST" and path in json_routes:
        try:
            payload = await request.json()
        except ValueError:
            return await call_next(request)  # FastAPI handles malformed requests.
        if not isinstance(payload, dict):
            return await call_next(request)
        dataset = payload.get("dataset", dataset)
    try:
        if path == "/api/datasets" and request.method == "POST":
            store = "live" if payload.get("pipeline_type") == "live" else "cached"
        elif path == "/api/db/init" and query.get("store") == "cached":
            store = "cached"
        elif path.startswith("/api/db/jobs/sb_job") and not dataset:
            store = "cached"
        elif dataset or path in {"/api/recommend", "/api/status", "/api/sections",
                                 "/api/db/health", "/api/db/clear", "/api/db/reload",
                                 "/api/db/upload-csv", "/api/db/ingest-default",
                                 "/api/db/articles/manual", "/api/db/jobs"} or path.startswith(("/api/articles", "/api/db/recommendations/")):
            if dataset is not None and not isinstance(dataset, str):
                return await call_next(request)
            if dataset and dataset.strip() == "public":
                return JSONResponse({"detail": "Select a registered dataset."}, status_code=404)
            if dataset and dataset.strip() != "default":
                store = dataset_store(dataset)
            else:
                store = dataset_store("default")
        elif path.startswith("/api/monitoring/"):
            store = "cached" if query.get("store") == "cached" else "live"
        with connection.use_store(store):
            return await call_next(request)
    except SQLAlchemyError:
        return JSONResponse({"detail": "Selected database is unavailable."}, status_code=503)
