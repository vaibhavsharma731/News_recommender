"""Process-wide model controls for the NewsRec web application."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src import model_registry

router = APIRouter(prefix="/api/models", tags=["Models"])


class RemoteWorkerPayload(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)


@router.get("/status")
def model_status():
    return model_registry.server_models.status()


@router.get("/details")
def model_details():
    return model_registry.server_models.details()


@router.post("/activate")
def activate_models():
    return model_registry.server_models.activate()


@router.post("/embedder/load")
def load_embedder():
    model_registry.server_models.activate()
    return model_registry.server_models.details()


@router.post("/embedder/unload")
def unload_embedder():
    try:
        return model_registry.server_models.unload_embedder()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/reranker/load")
def load_reranker():
    return model_registry.server_models.load_reranker()


@router.post("/reranker/unload")
def unload_reranker():
    try:
        return model_registry.server_models.unload_reranker()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/remote/disconnect")
def disconnect_remote_worker():
    try:
        return model_registry.server_models.disconnect_remote()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/remote")
def configure_remote_worker(payload: RemoteWorkerPayload):
    """Verify and use a changing Kaggle/Cloudflare worker URL for this server session."""
    try:
        return model_registry.server_models.configure_remote(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def require_models():
    state = model_status()["state"]
    if state == "ready":
        return
    detail = {
        "loading": "Model activation is in progress. Retry when the model is ready.",
        "disabled": "Neural models are disabled by NEWSREC_NEURAL=0.",
        "error": "Model activation failed. Click Retry Model on the main page.",
        "off": "Click Model On on the main page before starting this operation.",
    }
    raise HTTPException(status_code=409, detail=detail[state])
