"""
Dataset management REST API routes.
Provides complete CRUD and cloning for isolated experimentation datasets.
"""
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from db import connection
from sqlalchemy.exc import SQLAlchemyError
from db.connection import get_db
from db.dataset_repository import DatasetRepository
from src import model_registry

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


def _invalidate(dataset_id: str) -> None:
    # Late import avoids the server <-> router import cycle.
    from api.server import invalidate_dataset_runtime
    invalidate_dataset_runtime(dataset_id)


class CreateDatasetPayload(BaseModel):
    name: str = Field(..., min_length=2, max_length=100, description="Display name for the dataset")
    description: Optional[str] = Field("", description="Optional purpose or notes for this dataset")
    dataset_id: Optional[str] = Field(None, max_length=64, description="Optional custom unique dataset ID")
    pipeline_type: Optional[str] = Field("cached", description="Pipeline type: 'cached' or 'live'")
    remote_model_url: Optional[str] = Field(
        None, max_length=500, description="Optional changing Kaggle/Cloudflare worker URL for cached precompute"
    )


class CloneDatasetPayload(BaseModel):
    source_dataset_id: str = Field("default", description="Source dataset ID; default selects the primary cached dataset")
    with_embeddings: bool = Field(True, description="Whether to copy 384d embedding vectors")


@router.get("")
def list_datasets(pipeline_type: Optional[str] = None):
    """List each registry independently so a stopped RDS cannot hide Supabase."""
    split = connection.cached_engine is not None
    stores = ["live"] if not split or pipeline_type == "live" else ["cached", "live"]
    datasets, unavailable = [], []
    for store in stores:
        try:
            with connection.use_store(store), connection.SessionLocal() as db:
                connection.set_search_path(db, "public")
                rows = DatasetRepository.list_datasets(db, pipeline_type=pipeline_type)
                for row in rows:
                    row["database_store"] = "supabase" if store == "cached" else "primary"
                datasets.extend(rows)
        except SQLAlchemyError:
            unavailable.append(store)
        finally:
            connection.reset_search_path()
    if len(unavailable) == len(stores):
        raise HTTPException(503, detail="Selected database is unavailable.")
    return {"datasets": datasets, "total": len(datasets), "unavailable_stores": unavailable}


@router.post("")
def create_dataset(payload: CreateDatasetPayload, db: Session = Depends(get_db)):
    """Creates a new isolated PostgreSQL schema with independent articles and recommendations tables."""
    try:
        pipeline_type = payload.pipeline_type or "cached"
        if payload.remote_model_url and pipeline_type != "cached":
            raise ValueError("A remote model worker can only be attached to a cached precompute dataset.")
        model_status = None
        if payload.remote_model_url:
            model_status = model_registry.server_models.configure_remote(payload.remote_model_url)
        ds = DatasetRepository.create_dataset(
            db,
            name=payload.name,
            description=payload.description,
            dataset_id=payload.dataset_id,
            pipeline_type=pipeline_type,
        )
        _invalidate(ds["id"])
        return {
            "status": "success",
            "message": f"Isolated dataset '{ds['name']}' created successfully.",
            "dataset": ds,
            "model_status": model_status,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create dataset: {e}")


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Fetch complete metadata and live statistics for a specific dataset."""
    ds = DatasetRepository.get_dataset(db, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return ds


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """
    Deletes an isolated experimental dataset and drops its PostgreSQL schema.
    Protected datasets cannot be deleted.
    """
    try:
        ds_info = DatasetRepository.get_dataset(db, dataset_id)
        DatasetRepository.delete_dataset(db, dataset_id)
        _invalidate(dataset_id)
        if connection.cached_engine is not None and db.get_bind() is connection.engine and ds_info and ds_info["pipeline_type"] == "cached":
            from api.store_routing import refresh_default_store
            refresh_default_store()
        if ds_info and ds_info.get("schema_name") != dataset_id:
            _invalidate(ds_info["schema_name"])
        return {
            "status": "success",
            "message": f"Dataset '{dataset_id}' and all its isolated tables deleted.",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete dataset: {e}")


@router.post("/{dataset_id}/clone")
def clone_articles(
    dataset_id: str,
    payload: CloneDatasetPayload,
    db: Session = Depends(get_db),
):
    """
    Copies articles from a source dataset to this dataset without copying recommendations.
    Enables testing new recommendation logic on an identical article corpus.
    """
    try:
        from api.store_routing import dataset_store
        source_store = dataset_store(payload.source_dataset_id) if connection.cached_engine is not None else "live"
        with connection.use_store(source_store):
            cross_store = connection.active_engine() is not db.get_bind()
            if cross_store:
                with connection.SessionLocal() as source:
                    copied = DatasetRepository.clone_between_stores(
                        source, db, payload.source_dataset_id, dataset_id, payload.with_embeddings)
        if not cross_store:
            copied = DatasetRepository.clone_articles(
                db, payload.source_dataset_id, dataset_id, payload.with_embeddings)
        _invalidate(dataset_id)
        return {
            "status": "success",
            "message": f"Cloned {copied} articles into dataset '{dataset_id}'.",
            "copied_articles": copied,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clone failed: {e}")
