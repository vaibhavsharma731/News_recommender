"""Per-request controls. Shared relevance and publication checks stay mandatory."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Controls:
    ann: bool = True
    keywords: bool = True
    entities: bool = True
    events: bool = True
    clusters: bool = True
    links: bool = True
    context: bool = True
    freshness: bool = True
