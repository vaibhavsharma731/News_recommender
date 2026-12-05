"""Read-only, model-free ASGI entrypoint for the public Render demo.

The development server intentionally exposes editor, ingestion, model activation,
dataset mutation, and monitoring cleanup routes.  A public viewer must not expose
those operations.  Render starts this module instead of ``api.server`` so the
reader endpoints and static frontend remain available while mutating routes are
removed from the FastAPI router.
"""
from __future__ import annotations

import os


# Set this before importing api.server/config.  Stored cached recommendations and
# live article-to-article retrieval do not need either neural model.
os.environ.setdefault("NEWSREC_NEURAL", "0")

from api.server import app  # noqa: E402  (environment must be set first)


_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_PUBLIC_POST_PATHS = {"/api/recommend"}


def _is_safe(route) -> bool:
    methods = set(getattr(route, "methods", ()) or ())
    path = getattr(route, "path", "")
    mutating = methods & _MUTATING_METHODS
    return not mutating or path.startswith("/api/admin/control/") or (
        mutating == {"POST"} and path in _PUBLIC_POST_PATHS
    )


def make_read_only(application) -> None:
    """Remove public HTTP routes that can change data or activate models.

    Newer FastAPI versions retain included routers as lightweight wrapper routes
    instead of immediately flattening them.  Expand those wrappers explicitly so
    filtering applies to their real APIRoutes too.
    """
    safe_routes = []
    for route in application.router.routes:
        included = getattr(route, "original_router", None)
        if included is not None:
            safe_routes.extend(child for child in included.routes if _is_safe(child))
            continue
        if _is_safe(route):
            safe_routes.append(route)
    application.router.routes = safe_routes


make_read_only(app)
