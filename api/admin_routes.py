"""Protected operational controls for the NewsRec deployment."""
from __future__ import annotations

import hmac
import os
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

import config
from src import model_registry


router = APIRouter(prefix="/api/admin/control", tags=["Admin Control"])


class WorkerPayload(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)


def _authorize(x_admin_token: str | None = Header(None)) -> None:
    expected = os.getenv("NEWSREC_ADMIN_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Admin controls are not configured on this server.")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=401, detail="Invalid admin token.")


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


@router.get("/status")
def control_status(x_admin_token: str | None = Header(None)):
    _authorize(x_admin_token)
    rds, ce, free = _aws_clients()
    instance_id = _instance_id()
    response = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "rds": {"instance_id": instance_id, "status": "unknown"},
        "credits": {"available": False},
        "costs": {"available": False},
        "worker": {**model_registry.server_models.status(), "configured_url": config.REMOTE_MODEL_URL or None},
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
            "endpoint": (db.get("Endpoint") or {}).get("Address"),
        })
    except Exception as exc:
        response["rds"]["error"] = str(exc)

    try:
        plan = free.get_account_plan_state()
        remaining = plan.get("accountPlanRemainingCredits") or {}
        expires = plan.get("accountPlanExpirationDate")
        response["credits"] = {
            "available": True,
            "remaining": _money(remaining.get("amount")),
            "unit": remaining.get("unit", "USD"),
            "plan": plan.get("accountPlanType"),
            "status": plan.get("accountPlanStatus"),
            "expires_at": expires.isoformat() if expires else None,
        }
    except Exception as exc:
        response["credits"]["error"] = str(exc)

    try:
        start = (created.date() if created else date.today().replace(day=1)).isoformat()
        end = (date.today() + timedelta(days=1)).isoformat()
        if start == end:
            start = date.today().replace(day=1).isoformat()
        result = ce.get_cost_and_usage(
            TimePeriod={"Start": start, "End": end},
            Granularity="MONTHLY",
            Metrics=["UnblendedCost"],
            Filter={"Dimensions": {"Key": "SERVICE", "Values": ["Amazon Relational Database Service"]}},
        )
        total = sum(_money(row.get("Total", {}).get("UnblendedCost", {}).get("Amount")) for row in result["ResultsByTime"])
        response["costs"] = {"available": True, "rds_total_to_date": round(total, 4), "unit": "USD", "since": start}
    except Exception as exc:
        response["costs"]["error"] = str(exc)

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


@router.post("/worker")
def connect_worker(payload: WorkerPayload, x_admin_token: str | None = Header(None)):
    _authorize(x_admin_token)
    if not config.USE_NEURAL_MODELS:
        raise HTTPException(status_code=409, detail="Set NEWSREC_NEURAL=1 on this server before connecting a worker.")
    try:
        return model_registry.server_models.configure_remote(payload.url)
    except (ValueError, ConnectionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
