"""Protected operational controls for the NewsRec deployment."""
from __future__ import annotations

import hmac
import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, Field

import config
from db.connection import SessionLocal, store_storage, cached_store_id, use_store
from db.runtime_settings import set_runtime_setting
from src import model_registry


router = APIRouter(prefix="/api/admin/control", tags=["Admin Control"])
_billing_cache: dict = {"expires": 0.0, "payload": None}
_billing_lock = threading.Lock()


class WorkerPayload(BaseModel):
    url: str | None = Field(None, min_length=8, max_length=500)


def _authorize(x_admin_token: str | None = Header(None)) -> None:
    expected = os.getenv("NEWSREC_ADMIN_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Admin controls are not configured on this server.")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=401, detail="Invalid admin token.")


def _is_authorized(x_admin_token: str | None) -> bool:
    expected = os.getenv("NEWSREC_ADMIN_TOKEN", "").strip()
    return bool(expected and x_admin_token and hmac.compare_digest(x_admin_token, expected))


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
        credits = ce.get_cost_and_usage(
            TimePeriod={"Start": start, "End": (date.today() + timedelta(days=1)).isoformat()},
            Granularity="MONTHLY", Metrics=["UnblendedCost"],
            Filter={"And": [
                {"Dimensions": {"Key": "SERVICE", "Values": ["Amazon Relational Database Service"]}},
                {"Dimensions": {"Key": "RECORD_TYPE", "Values": ["Credit"]}},
            ]},
        )
        credit_used = -sum(_money(row.get("Total", {}).get("UnblendedCost", {}).get("Amount")) for row in credits["ResultsByTime"])
        payload["costs"] = {"rds_credit_used": round(credit_used, 4),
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


@router.get("/storage")
def storage_status():
    return {"stores": store_storage(), "cached_store_id": cached_store_id(),
            "free_plan_limit_bytes": 500_000_000}


@router.get("/status")
def control_status(
    refresh_billing: bool = Query(False),
    x_admin_token: str | None = Header(None),
):
    rds, ce, free = _aws_clients()
    instance_id = _instance_id()
    response = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "rds": {"instance_id": instance_id, "status": "unknown"},
        "credits": {"available": False},
        "costs": {"available": False},
        "worker": {**model_registry.server_models.status(), "configured": bool(config.REMOTE_MODEL_URL)},
        "seven_day_warning": "AWS automatically restarts a stopped RDS instance after 7 consecutive days.",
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
    except Exception as exc:
        response["rds"]["error"] = "AWS RDS status is currently unavailable."

    response.update(_billing_status(ce, free, created, force=refresh_billing and _is_authorized(x_admin_token)))

    if config.REMOTE_MODEL_URL:
        try:
            health = model_registry.verify_remote_worker(config.REMOTE_MODEL_URL)
            response["worker"].update({"online": True, "device": health.get("device")})
        except Exception as exc:
            response["worker"].update({"online": False, "error": str(exc)})
    else:
        response["worker"]["online"] = False
    return response


@router.post("/rds/{action}")
def change_rds_state(action: Literal["start", "stop"], x_admin_token: str | None = Header(None)):
    _authorize(x_admin_token)
    rds, _, _ = _aws_clients()
    instance_id = _instance_id()
    try:
        if action == "start":
            db = rds.start_db_instance(DBInstanceIdentifier=instance_id)["DBInstance"]
        else:
            db = rds.stop_db_instance(DBInstanceIdentifier=instance_id)["DBInstance"]
        return {"instance_id": instance_id, "status": db.get("DBInstanceStatus"), "action": action}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/authorize")
def authorize_actions(x_admin_token: str | None = Header(None)):
    _authorize(x_admin_token)
    return {"authorized": True}


@router.post("/worker")
def connect_worker(payload: WorkerPayload, x_admin_token: str | None = Header(None)):
    _authorize(x_admin_token)
    if not config.USE_NEURAL_MODELS:
        raise HTTPException(status_code=409, detail="Set NEWSREC_NEURAL=1 on this server before connecting a worker.")
    try:
        url = payload.url or config.REMOTE_MODEL_URL
        if not url:
            raise HTTPException(status_code=409, detail="Set a worker URL before reconnecting.")
        result = model_registry.server_models.configure_remote(url)
        with use_store("cached"), SessionLocal() as db:
            set_runtime_setting(db, "remote_model_url", config.REMOTE_MODEL_URL)
        return result
    except (ValueError, ConnectionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
