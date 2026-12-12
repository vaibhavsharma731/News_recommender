"""HTTP request model and effective settings shared by recommendation paths."""

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

import config


class RecommendRequest(BaseModel):
    query: Optional[str] = None
    article_id: Optional[str] = None
    dataset: Optional[str] = "default"
    top_k: int = config.TOP_K
    method: str = "hybrid+rerank"
    use_boosts: bool = True
    diversify: bool = True
    calibrate: bool = True
    year: Optional[int] = Field(None, ge=1900, le=2200)
    # V2 is the sole active engine profile across live and precomputed pipelines.
    algorithm: Literal['v2'] = 'v2'
    fresh_live_run: bool = False
    section: Optional[str] = None
    subsection: Optional[str] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    result_sort: Literal["relevance", "newest", "oldest"] = "relevance"
    model_version: Optional[str] = "384d"
    candidate_strategy: Optional[str] = "quota"
    # UI-facing retrieval mode.  Mapped to candidate_strategy so older clients keep
    # working; an explicit candidate_strategy always wins when both are supplied.
    retrieval_mode: Optional[Literal["hybrid", "dense_only", "lexical_only"]] = None
    as_of: Optional[datetime] = None
    # Live entity intelligence (article path only).  ``None`` means "use the
    # deployment default", so an old request is byte-identical to the baseline.
    use_entity_ranking: Optional[bool] = None
    entity_strength: float = Field(1.0, ge=0.0, le=1.0)
    # Experimental 5-class relationship ranker (research-only, default OFF).
    use_experimental_ranker: Optional[bool] = None
    experimental_influence: Optional[float] = Field(None, ge=0.0, le=config.LIVE_L2_MAX_INFLUENCE)
    experimental_shadow: Optional[bool] = None


def live_feature_settings(body: RecommendRequest) -> dict:
    """Resolve requested vs effective Live feature switches.

    ``None`` on a request means "deployment default".  An explicit ``False`` is
    always honoured, even when the deployment default is ON.
    """
    entity_requested = (config.LIVE_ENTITY_RANKING_ENABLED
                        if body.use_entity_ranking is None else bool(body.use_entity_ranking))
    l2_requested = (config.LIVE_L2_ENABLED
                    if body.use_experimental_ranker is None else bool(body.use_experimental_ranker))
    influence = (config.LIVE_L2_DEFAULT_INFLUENCE
                 if body.experimental_influence is None else float(body.experimental_influence))
    influence = max(0.0, min(float(config.LIVE_L2_MAX_INFLUENCE), influence))
    shadow = (config.LIVE_L2_DEFAULT_SHADOW
              if body.experimental_shadow is None else bool(body.experimental_shadow))
    return {
        "entity_requested": bool(entity_requested),
        "entity_strength": max(0.0, min(1.0, float(body.entity_strength))),
        "l2_requested": bool(l2_requested),
        "l2_influence": influence,
        "l2_shadow": bool(shadow),
    }


def live_cache_feature_token(settings: dict) -> str:
    """Stable cache identity for feature switches and model versions."""
    l2_sha = ""
    if settings["l2_requested"]:
        from src.experimental_ranker import get_ranker
        l2_sha = get_ranker().artifact_sha256 or "missing"
    return repr((
        config.ENTITY_EXTRACTION_VERSION,
        settings["entity_requested"], round(settings["entity_strength"], 4),
        settings["l2_requested"], round(settings["l2_influence"], 4), settings["l2_shadow"],
        config.GLINER_MODEL, config.GLINER_REVISION, l2_sha,
    ))
