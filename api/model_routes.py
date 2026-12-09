"""Process-wide model controls for the NewsRec web application."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import config
from src import model_registry

router = APIRouter(prefix="/api/models", tags=["Models"])


class RemoteWorkerPayload(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)
    role: str = Field("precompute", pattern="^(precompute|live)$")


@router.get("/status")
def model_status():
    precompute = {**model_registry.worker_status("precompute"), **model_registry.server_models.status()}
    return {**precompute, "workers": {"precompute": precompute, "live": model_registry.worker_status("live")}}


@router.post("/activate")
def activate_models():
    return model_registry.server_models.activate()


@router.post("/remote")
def configure_remote_worker(payload: RemoteWorkerPayload):
    """Verify and use a changing Kaggle/Cloudflare worker URL for this server session."""
    try:
        return model_registry.server_models.configure_remote(payload.url, payload.role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def require_models():
    state = model_registry.server_models.status()["state"]
    if state == "ready":
        return
    detail = {
        "loading": "Model activation is in progress. Retry when the model is ready.",
        "disabled": "Neural models are disabled by NEWSREC_NEURAL=0.",
        "error": "Model activation failed. Click Retry Model on the main page.",
        "off": "Click Model On on the main page before starting this operation.",
    }
    raise HTTPException(status_code=409, detail=detail.get(state, "Connect and activate the precompute worker before uploading CSV."))


def require_live_models():
    """Live ingestion uses its own remote worker, independent of Precompute activation."""
    if config.LIVE_CPU or config.LIVE_MODEL_URL:
        return
    if config.USE_NEURAL_MODELS and not config.PRECOMPUTE_MODEL_URL:
        return require_models()  # local development with an explicitly activated model
    raise HTTPException(status_code=409, detail="Connect the Live Kaggle worker before Live CSV upload or preprocessing.")
