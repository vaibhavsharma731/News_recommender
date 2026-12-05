"""Protected operational controls for the NewsRec deployment."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Cookie, Header, HTTPException, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy import text

import config
from db.connection import SessionLocal
from db.runtime_settings import set_runtime_setting
from monitoring.stage_timer import sanitize_log_message
from src import model_registry


router = APIRouter(prefix="/api/admin/control", tags=["Admin Control"])
_billing_cache: dict = {"expires": 0.0, "payload": None}
_billing_lock = threading.Lock()
_SESSION_COOKIE = "newsrec_owner_session"
_SESSION_TTL_S = 12 * 3600


class WorkerPayload(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)


class SessionLoginPayload(BaseModel):
    token: Optional[str] = Field(None, max_length=500)


def _expected_token() -> str:
    return os.getenv("NEWSREC_ADMIN_TOKEN", "").strip()


def _sign_session(exp_ts: int, secret: str) -> str:
    key = hashlib.sha256(f"newsrec-owner:{secret}".encode("utf-8")).digest()
    msg = f"{exp_ts}".encode("utf-8")
    sig = hmac.new(key, msg, hashlib.sha256).hexdigest()
    return f"{exp_ts}.{sig}"


def _verify_session_cookie(cookie_val: Optional[str]) -> bool:
    expected = _expected_token()
    if not expected or not cookie_val or "." not in cookie_val:
        return False
    try:
        exp_str, sig = cookie_val.split(".", 1)
        exp_ts = int(exp_str)
        if exp_ts < int(time.time()):
            return False
        expected_cookie = _sign_session(exp_ts, expected)
        return hmac.compare_digest(cookie_val, expected_cookie)
    except Exception:
        return False


def _is_authorized(x_admin_token: str | None = None, owner_session: str | None = None) -> bool:
    expected = _expected_token()
    if not expected:
        return False
    if x_admin_token and hmac.compare_digest(x_admin_token, expected):
        return True
    return _verify_session_cookie(owner_session)


def _authorize(
    x_admin_token: str | None = Header(None),
    newsrec_owner_session: str | None = Cookie(None),
) -> None:
    if not _expected_token():
        raise HTTPException(status_code=503, detail="Admin controls are not configured on this server.")
    if not _is_authorized(x_admin_token, newsrec_owner_session):
        raise HTTPException(status_code=401, detail="Owner session required or invalid admin token.")


def _aws_clients():
    try:
        import boto3
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="AWS control support is not installed.") from exc
    region = os.getenv("NEWSREC_AWS_REGION", "ap-south-1")
    return (
        boto3.client("rds", region_name=region),
        boto3.client("ce", region_name="us-east-1"),
        boto3.client("freetier", region_name="us-east-1"),
    )


def _instance_id() -> str:
    return os.getenv("NEWSREC_RDS_INSTANCE_ID", "newsrec-demo").strip()


def _money(value) -> float:
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return 0.0


def _billing_status(ce, free, created, force: bool = False) -> dict:
    now = time.monotonic()
    with _billing_lock:
        if not force and _billing_cache["payload"] and now < _billing_cache["expires"]:
            return {**_billing_cache["payload"], "from_cache": True}

    checked_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "credits": {"available": False, "checked_at": checked_at},
        "costs": {"available": False, "checked_at": checked_at},
    }
    try:
        plan = free.get_account_plan_state()
        remaining = plan.get("accountPlanRemainingCredits") or {}
        expires = plan.get("accountPlanExpirationDate")
        payload["credits"] = {
            "available": True,
            "remaining": _money(remaining.get("amount")),
            "unit": remaining.get("unit", "USD"),
            "plan": plan.get("accountPlanType"),
            "status": plan.get("accountPlanStatus"),
            "expires_at": expires.isoformat() if expires else None,
            "checked_at": checked_at,
        }
    except Exception as exc:
        payload["credits"]["error"] = str(exc)

    try:
        start = (created.date() if created else date.today().replace(day=1)).isoformat()
        data_through = date.today().isoformat()
        result = ce.get_cost_and_usage(
            TimePeriod={"Start": start, "End": (date.today() + timedelta(days=1)).isoformat()},
            Granularity="MONTHLY",
            Metrics=["UnblendedCost"],
            Filter={"Dimensions": {"Key": "SERVICE", "Values": ["Amazon Relational Database Service"]}},
        )
        rows = result["ResultsByTime"]
        total = sum(_money(row.get("Total", {}).get("UnblendedCost", {}).get("Amount")) for row in rows)
        payload["costs"] = {
            "available": True,
            "rds_total_to_date": round(total, 4),
            "unit": "USD",
            "since": start,
            "data_through": data_through,
            "estimated": any(bool(row.get("Estimated")) for row in rows),
            "checked_at": checked_at,
            "note": "AWS Cost Explorer can lag behind current usage by several hours.",
        }
    except Exception as exc:
        payload["costs"]["error"] = str(exc)

    with _billing_lock:
        _billing_cache.update({"expires": time.monotonic() + 900, "payload": payload})
    return {**payload, "from_cache": False}


def _count_active_jobs_safe() -> int:
    """Count running/pending jobs without failing if RDS/PostgreSQL is currently stopped."""
    if not SessionLocal:
        return 0
    try:
        with SessionLocal() as db:
            total = 0
            schemas = ["public"] + [
                r[0] for r in db.execute(text(
                    "SELECT schema_name FROM public.datasets WHERE schema_name <> 'public'"
                )).fetchall() if r[0]
            ]
            for sch in schemas:
                safe = re.sub(r"[^a-zA-Z0-9_]", "", str(sch))
                if safe and db.execute(text("SELECT to_regclass(:t)"), {"t": f"{safe}.ingestion_jobs"}).scalar():
                    total += int(db.execute(text(
                        f"SELECT count(*) FROM {safe}.ingestion_jobs WHERE status IN ('pending', 'processing')"
                    )).scalar() or 0)
            return total
    except Exception:
        return 0


@router.get("/session")
def get_owner_session(
    x_admin_token: str | None = Header(None),
    newsrec_owner_session: str | None = Cookie(None),
):
    """Report whether the caller holds an active server-validated owner session."""
    return {
        "configured": bool(_expected_token()),
        "authenticated": _is_authorized(x_admin_token, newsrec_owner_session),
    }


@router.post("/session")
def create_owner_session(
    response: Response,
    payload: SessionLoginPayload | None = None,
    x_admin_token: str | None = Header(None),
):
    """Establish an HttpOnly signed owner session so repeated token entry is unnecessary."""
    expected = _expected_token()
    if not expected:
        raise HTTPException(status_code=503, detail="Admin controls are not configured on this server.")
    candidate = (payload.token if payload and payload.token else x_admin_token) or ""
    if not hmac.compare_digest(candidate.strip(), expected):
        raise HTTPException(status_code=401, detail="Invalid admin token.")
    exp_ts = int(time.time()) + _SESSION_TTL_S
    cookie_val = _sign_session(exp_ts, expected)
    response.set_cookie(
        key=_SESSION_COOKIE,
        value=cookie_val,
        max_age=_SESSION_TTL_S,
        httponly=True,
        samesite="lax",
        secure=bool(os.getenv("RENDER")),
    )
    return {
        "authenticated": True,
        "expires_at": datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat(),
    }


@router.delete("/session")
def delete_owner_session(response: Response):
    response.delete_cookie(key=_SESSION_COOKIE, samesite="lax")
    return {"authenticated": False}


@router.get("/status")
def control_status(
    refresh_billing: bool = Query(False),
    x_admin_token: str | None = Header(None),
    newsrec_owner_session: str | None = Cookie(None),
):
    authed = _is_authorized(x_admin_token, newsrec_owner_session)
    rds, ce, free = _aws_clients()
    instance_id = _instance_id()
    response = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "session_authenticated": authed,
        "rds": {"instance_id": instance_id, "status": "unknown"},
        "credits": {"available": False},
        "costs": {"available": False},
        "worker": {
            **model_registry.server_models.status(),
            "details": model_registry.server_models.details(),
            "configured": bool(config.REMOTE_MODEL_URL),
        },
        "active_job_count": _count_active_jobs_safe(),
        "seven_day_warning": "AWS automatically restarts a stopped RDS instance after 7 consecutive days. Storage and backup charges may continue while stopped.",
    }
    created = None
    try:
        db = rds.describe_db_instances(DBInstanceIdentifier=instance_id)["DBInstances"][0]
        created = db.get("InstanceCreateTime")
        response["rds"].update({
            "status": db.get("DBInstanceStatus", "unknown"),
            "class": db.get("DBInstanceClass"),
            "engine": db.get("Engine"),
            "storage_gb": db.get("AllocatedStorage"),
            "publicly_accessible": db.get("PubliclyAccessible", False),
            "automatic_restart_at": (
                db.get("AutomaticRestartTime").isoformat() if db.get("AutomaticRestartTime") else None
            ),
        })
    except Exception:
        response["rds"]["error"] = "AWS RDS status is currently unavailable."

    response.update(_billing_status(ce, free, created, force=refresh_billing and authed))

    if config.REMOTE_MODEL_URL:
        try:
            health = model_registry.verify_remote_worker(config.REMOTE_MODEL_URL)
            response["worker"].update({"online": True, "device": health.get("device")})
        except Exception as exc:
            response["worker"].update({"online": False, "error": sanitize_log_message(str(exc), 200)})
    else:
        response["worker"]["online"] = False
    return response


@router.post("/rds/{action}")
def change_rds_state(
    action: Literal["start", "stop"],
    x_admin_token: str | None = Header(None),
    newsrec_owner_session: str | None = Cookie(None),
):
    _authorize(x_admin_token, newsrec_owner_session)
    if action == "stop":
        active_jobs = _count_active_jobs_safe()
        if active_jobs > 0:
            raise HTTPException(
                status_code=409,
                detail=f"{active_jobs} active background job(s) running. Cancel or wait for completion before stopping RDS.",
            )
    rds, _, _ = _aws_clients()
    instance_id = _instance_id()
    try:
        if action == "start":
            db = rds.start_db_instance(DBInstanceIdentifier=instance_id)["DBInstance"]
        else:
            db = rds.stop_db_instance(DBInstanceIdentifier=instance_id)["DBInstance"]
        return {"instance_id": instance_id, "status": db.get("DBInstanceStatus"), "action": action}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=sanitize_log_message(str(exc), 250)) from exc


@router.post("/authorize")
def authorize_actions(
    x_admin_token: str | None = Header(None),
    newsrec_owner_session: str | None = Cookie(None),
):
    _authorize(x_admin_token, newsrec_owner_session)
    return {"authorized": True}


@router.post("/worker")
def connect_worker(
    payload: WorkerPayload,
    x_admin_token: str | None = Header(None),
    newsrec_owner_session: str | None = Cookie(None),
):
    _authorize(x_admin_token, newsrec_owner_session)
    if not config.USE_NEURAL_MODELS:
        raise HTTPException(status_code=409, detail="Set NEWSREC_NEURAL=1 on this server before connecting a worker.")
    try:
        result = model_registry.server_models.configure_remote(payload.url)
        with SessionLocal() as db:
            set_runtime_setting(db, "remote_model_url", config.REMOTE_MODEL_URL)
        return result
    except (ValueError, ConnectionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
