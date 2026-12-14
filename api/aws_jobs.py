"""Single, time-limited SageMaker Processing slot for Live V2-C."""
import hashlib
import os
import secrets
from datetime import datetime, timezone
from functools import lru_cache
from time import monotonic, sleep
from threading import Lock, Thread
from uuid import uuid4

from fastapi import APIRouter, Form, HTTPException, UploadFile
from pydantic import BaseModel

from api import kaggle_bundle, kaggle_jobs as jobs
from api.v2c_direct import aws
from db import kaggle_queue as queue
from deploy.kaggle_job import check_v2c

router = APIRouter(prefix="/aws")
IMAGE = "763104351884.dkr.ecr.ap-south-1.amazonaws.com/pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker"


@lru_cache
def resources():
    if os.getenv("NEWSREC_AWS_REGION", "ap-south-1") != "ap-south-1":
        raise HTTPException(409, "AWS GPU is configured for Mumbai only.")
    account = aws("sts").get_caller_identity()["Account"]
    return f"newsrec-processing-{account}-ap-south-1", f"arn:aws:iam::{account}:role/NewsRecProcessing"


@lru_cache(maxsize=2)
def quota(period):
    return int(aws("service-quotas").get_service_quota(
        ServiceCode="sagemaker", QuotaCode="L-2F1EB012")["Quota"]["Value"])


def capacity():
    try:
        return quota(int(monotonic() // 120))
    except Exception:
        return None


def spec(run, minutes):
    bucket, role = resources()
    return dict(ProcessingJobName="newsrec-v2c-" + run, RoleArn=role,
                AppSpecification=dict(ImageUri=IMAGE, ContainerEntrypoint=[
                    "python", "/opt/ml/processing/input/main.py"]),
                ProcessingResources=dict(ClusterConfig=dict(
                    InstanceCount=1, InstanceType="ml.g4dn.xlarge", VolumeSizeInGB=40)),
                StoppingCondition=dict(MaxRuntimeInSeconds=minutes * 60),
                ProcessingInputs=[dict(InputName="bootstrap", S3Input=dict(
                    S3Uri=f"s3://{bucket}/jobs/{run}/", LocalPath="/opt/ml/processing/input",
                    S3DataType="S3Prefix", S3InputMode="File"))])


def snapshot(engine):
    with queue.tx(engine) as db:
        return queue.power(db, worker="aws"), queue.latest(db, "aws")


def close(engine, run, state):
    queue.finish(engine, run, "failed", provider=state, worker="aws")
    try:
        aws("s3").delete_object(Bucket=resources()[0], Key=f"jobs/{run}/main.py")
    except Exception:
        pass  # Lifecycle expires the revoked bootstrap.


def reconcile(engine, row):
    run = row["id"]
    params = dict(ProcessingJobName="newsrec-v2c-" + run)
    client = aws("sagemaker")
    try:
        state = client.describe_processing_job(**params)["ProcessingJobStatus"]
    except client.exceptions.ClientError as exc:
        err = exc.response["Error"]
        if (err["Code"] in ("ValidationException", "ResourceNotFound")
                and any(x in err["Message"].lower() for x in ("not found", "could not find", "does not exist"))
                and (datetime.now(timezone.utc) - row["created"]).total_seconds() > 180):
            close(engine, run, "Missing")
            return "Missing"
        raise
    if state in ("Stopped", "Completed", "Failed"):
        close(engine, run, state)
    elif state == "InProgress" and row["command"] == "stop":
        client.stop_processing_job(**params)
        state = "Stopping"
    return state


_watching = set()
_lock = Lock()


def monitor(engine, run):
    """Continue release checks after the dashboard closes."""
    def watch():
        try:
            for _ in range(300):
                sleep(30)
                try:
                    _, row = snapshot(engine)
                    if not row or row["id"] != run or row["confirmed"]:
                        return
                    reconcile(engine, row)
                except Exception:
                    continue
        finally:
            with _lock:
                _watching.discard(run)

    with _lock:
        if run not in _watching:
            _watching.add(run)
            Thread(target=watch, daemon=True, name="aws-processing").start()


@router.get("")
def status():
    engine = jobs.database()
    gate, row = snapshot(engine)
    provider = None
    if row and not row["confirmed"]:
        try:
            provider = reconcile(engine, row)
        except Exception:
            provider = "Awaiting AWS confirmation"
        gate, row = snapshot(engine)
        if row and not row["confirmed"]:
            monitor(engine, row["id"])
    fields = "id dataset created claimed confirmed result metrics minutes command state provider"
    return dict(**gate, quota=capacity(), provider=provider,
                job={k: row[k] for k in fields.split()} if row else None)


class Switch(BaseModel):
    enabled: bool


@router.post("/power")
def power(change: Switch):
    engine = jobs.database()
    if change.enabled:
        jobs.relay_url()
        if not capacity():
            raise HTTPException(409, "Check Mumbai SageMaker processing quota L-2F1EB012 and IAM access.")
    queue.switch(engine, change.enabled, "aws")
    return status()


@router.post("/run")
def submit(file: UploadFile, dataset: str = Form(..., max_length=64),
           batch: int = Form(64, ge=1, le=128), minutes: int = Form(30, ge=15, le=120),
           generation: int = Form(..., ge=0)):
    from live_pipline_v2.datasets import catalog
    from live_pipline_v2.ingestion import cursor
    engine = jobs.database()
    gate, previous = snapshot(engine)
    if not gate["enabled"] or generation != gate["generation"] or not capacity():
        raise HTTPException(409, "Check AWS power and GPU quota before uploading.")
    if previous and not previous["confirmed"]:
        raise HTTPException(409, "Wait for AWS to release the previous server.")
    if os.getenv("NEWSREC_V2C_ENABLED") != "1":
        raise HTTPException(409, "Enable Live V2-C on this backend.")
    with cursor(engine) as cur:
        if dataset not in {item["id"] for item in catalog(cur)}:
            raise HTTPException(422, "Choose an existing V2-C database.")
    check_v2c(engine, dataset, worker="aws")
    size, digest = jobs.validate_file(file, "v2c")
    keys = jobs.article_keys(file.file)
    run, token = uuid4().hex, secrets.token_hex(32)
    code = kaggle_bundle.build("v2c", run, False, processing=True,
                               relay=(jobs.relay_url() + "-aws", token))
    params = spec(run, minutes)
    fields = dict(id=run, role="v2c", dataset=dataset, transport="relay", split=False,
                  target=queue.fingerprint(engine.url), batch=batch, bytes=size, digest=digest,
                  minutes=minutes, relay_hash=hashlib.sha256(token.encode()).digest())
    try:
        queue.stage(engine, fields, file.file, generation, "aws", keys)
    except queue.Conflict as exc:
        raise HTTPException(409, str(exc)) from None
    submitted = False
    try:
        aws("s3").put_object(Bucket=resources()[0], Key=f"jobs/{run}/main.py",
                             Body=code, ServerSideEncryption="AES256")
        # Serialize launch with Off. A power change during upload revokes admission.
        with queue.tx(engine) as db:
            current = queue.power(db, True, "aws")
            if current["enabled"] and current["generation"] == generation:
                submitted = True
                aws("sagemaker").create_processing_job(**params)
        if not submitted:
            close(engine, run, "Withdrawn")
    except Exception as exc:
        error = getattr(exc, "response", {}).get("Error", {}).get("Code")
        if not submitted or error in {"AccessDeniedException", "AccessDenied", "ValidationException",
                                     "ResourceLimitExceeded", "ResourceNotFound"}:
            close(engine, run, error or "UploadFailed")
        else:
            monitor(engine, run)
        raise HTTPException(502, "AWS submission unconfirmed. Check status before retrying.") from None
    return status()
