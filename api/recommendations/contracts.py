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
    # Accepted for compatibility with older clients.
    use_entity_ranking: Optional[bool] = None
    entity_strength: float = Field(1.0, ge=0.0, le=1.0)

    def requested_live_settings(self) -> dict:
        """Keep the caller's raw overrides separate from the shared score cache."""
        return {
            "use_entity_ranking": self.use_entity_ranking,
            "entity_strength": self.entity_strength,
            "retrieval_mode": self.retrieval_mode,
        }


def live_feature_settings(body: RecommendRequest) -> dict:
    """Legacy request fields are accepted but cannot change Live scores."""
    return {
        "entity_requested": False,
        "entity_strength": 0.0,
    }


def live_cache_feature_token(settings: dict) -> str:
    """Stable cache identity for feature switches and model versions."""
    return "live-without-entity-ranking-v1"
