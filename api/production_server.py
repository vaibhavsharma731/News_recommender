"""Production ASGI entrypoint with protected editor mutations."""
from __future__ import annotations

from copy import copy
import hmac
import os

from fastapi import Request
from fastapi.responses import JSONResponse


# Set this before importing api.server/config.  Stored cached recommendations and
# live article-to-article retrieval do not need either neural model.
os.environ.setdefault("NEWSREC_NEURAL", "0")

from api.server import app as editor_app  # noqa: E402

# Give the production entry point its own middleware stack. Both entry points
# serve the same routes, including when imported into one test process.
app = copy(editor_app)
app.user_middleware = list(editor_app.user_middleware)
app.middleware_stack = None


_MUTATING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_PUBLIC_POST_PATHS = {"/api/recommend"}


@app.middleware("http")
async def protect_production_mutations(request: Request, call_next):
    path = request.url.path.rstrip("/") or "/"
    needs_token = (
        request.method.upper() in _MUTATING_METHODS
        and path not in _PUBLIC_POST_PATHS
        and not path.startswith("/api/admin/control")
    )
    if needs_token:
        expected = os.getenv("NEWSREC_ADMIN_TOKEN", "").strip()
        supplied = request.headers.get("X-Admin-Token", "")
        if not expected or not supplied or not hmac.compare_digest(supplied, expected):
            return JSONResponse(status_code=401, content={
                "detail": "Open Admin Control and unlock protected actions first."
            })
    return await call_next(request)
