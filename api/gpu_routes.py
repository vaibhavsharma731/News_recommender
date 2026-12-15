"""Single-process dashboard for private NewsRec notebook runs."""
import hmac
import os
import re
import secrets
from threading import Event, Lock, RLock, Thread
from time import time
from types import SimpleNamespace
from typing import Literal

import requests
from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, Form
from sqlalchemy.exc import SQLAlchemyError
from api import kaggle_jobs as jobs
from api import v2c_direct, v2c_relay
from db import kaggle_queue as queue
from pydantic import BaseModel, Field

import config
from api import kaggle_provider as kaggle
from api.admin_routes import _authorize
from src import compute_control as control, model_registry

PREFIX = "/api/admin/control/gpu"
router = APIRouter(prefix=PREFIX)
router.include_router(v2c_relay.router)
router.include_router(v2c_direct.router)
admin = [Depends(_authorize)]
Role = Literal["precompute", "live", "v2c"]
TERMINAL = {"ended", "failed", "prepared", "expired"}
_lock = RLock()
_runs = {}
_submitting: set[str] = set()
_quota_lock = Lock()
_quota = {}
_manual = {}


class Command(BaseModel):
    role: Role
    action: Literal["prepare", "start", "colab", "download", "pause", "resume", "save-stop", "stop", "auto"]
    minutes: int = Field(60, ge=15, le=720)
    auto_stop: bool = True
    enable_power: bool = False


class Pair(BaseModel):
    role: Role
    run: str = Field(pattern=r"^[a-f0-9]{48}$")
    url: str = Field(pattern=r"^https://[a-z0-9-]{1,63}\.trycloudflare\.com$")


def callback():
    origin = (os.getenv("NEWSREC_DASHBOARD_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").rstrip("/")
    if re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::\d{1,5})?", origin):
        return origin + PREFIX + "/pair"
    return ""


def enabled(role):
    if role == "v2c":
        return os.getenv("NEWSREC_V2C_ENABLED", "0" if os.getenv("RENDER") else "1") == "1"
    return role != "live" or not config.LIVE_CPU


def release(r):
    if not r.get("prior"):
        return
    if r["role"] == "v2c":
        if os.getenv("NEWSREC_V2C_WORKER_URL") == r["url"]:
            os.environ["NEWSREC_V2C_WORKER_URL"] = r["prior"]["url"]
    else:
        model_registry.server_models.release_remote(r["role"], r["url"], r["prior"])
    r.pop("prior")


def finish(r, state, message):
    with _lock:
        release(r)
        r.update(state=state, message=message, ended=time(), metrics={})
        r["wake"].set()


def install(r, url):
    role = r["role"]
    if role == "v2c":
        from live_pipline_v2.ingestion import verify_worker
        if verify_worker(SimpleNamespace(base_url=url)).get("v2c_version") != 1:
            raise ValueError("Incorrect V2-C version")
        prior = dict(url=os.getenv("NEWSREC_V2C_WORKER_URL", ""))
        os.environ["NEWSREC_V2C_WORKER_URL"] = url
    else:
        prior = dict(url=config.LIVE_MODEL_URL if role == "live" else config.PRECOMPUTE_MODEL_URL,
                     remote=config.REMOTE_MODEL_URL, neural=config.USE_NEURAL_MODELS,
                     strict=model_registry._runtime_remote_strict)
        model_registry.server_models.configure_remote(url, role)
    return prior


def verify_pair(r, url):
    """The URL is untrusted until the worker proves it has the shared secret."""
    if not re.fullmatch(r"https://[a-z0-9-]{1,63}\.trycloudflare\.com", url):
        raise ValueError("Untrusted worker")
    challenge = secrets.token_hex(16)
    proof = requests.get(url + "/newsrec/proof", params={"challenge": challenge},
                         timeout=(3, 6), allow_redirects=False)
    message = "|".join((r["provider"], r["role"], r["run"], url, challenge))
    expected = hmac.digest(config.REMOTE_MODEL_TOKEN.encode(), message.encode(), "sha256").hex()
    if proof.status_code != 200 or not hmac.compare_digest(proof.json()["proof"], expected):
        raise ValueError("Worker identity mismatch")


def connect(r, url):
    with r["pair_lock"]:
        with _lock:
            if r["state"] in TERMINAL or _runs.get(r["role"]) is not r:
                raise ValueError("Closed")
            if r.get("url"):
                if r["url"] != url:
                    raise ValueError("Already paired")
                return
        verify_pair(r, url)
        if control.busy(r["role"]) and not r["stop"]:
            raise ValueError("Job already running")
        prior = None if r["stop"] else install(r, url)
        with _lock:
            r.update(url=url, prior=prior, startup=round(time() - r["started"], 2))
            if r["state"] in TERMINAL:
                release(r)
                return
            r.update(state="stopping" if r["stop"] else "ready", message="Worker verified", seen=time())
            r["wake"].set()


@router.post("/pair")
def pair(body: Pair):
    with _lock:
        r = _runs.get(body.role)
        if not r or not hmac.compare_digest(body.run, r["run"]) or r.get("prepare"):
            raise HTTPException(403, "No matching pairing request")
    try:
        connect(r, body.url)
    except Exception:
        raise HTTPException(409, "Pairing failed or worker is still starting") from None
    return {"paired": True}


def poll_worker(r):
    headers = {"X-Worker-Token": config.REMOTE_MODEL_TOKEN}
    if r["stop"] and not control.busy(r["role"]):
        response = requests.post(r["url"] + "/newsrec/stop", params={"run": r["run"]},
                                 headers=headers, timeout=8, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError("Stop rejected")
        if r["provider"] == "colab":
            finish(r, "ended", "Worker stopped. Disconnect the runtime in Colab.")
        else:
            with _lock:
                release(r)
                r.update(stop_sent=True, message="Shutdown acknowledged. Waiting for Kaggle.")
        return
    response = requests.get(r["url"] + "/newsrec/metrics", headers=headers,
                            timeout=7, allow_redirects=False)
    if response.status_code != 200:
        raise ValueError("Worker unavailable")
    data = response.json()
    with _lock:
        r.update(metrics={"devices": data["devices"], "uptime": data["uptime"]}, seen=time(),
                 state="stopping" if r["stop"] else "ready", message="Worker online")


def monitor(r):
    role, remote = r["role"], r["provider"] == "kaggle"
    if remote:
        try:
            if r["stop"]:
                finish(r, "ended", "Cancelled before submission")
                return
            r["version"] = kaggle.submit(role, r["run"], r["minutes"], r["prepare"], callback())
        except Exception:
            finish(r, "failed", "Submission unconfirmed. Check the private notebook, API token, Internet and GPU access before retrying.")
            return
        if r["prepare"]:
            finish(r, "prepared", "Private notebook saved. Grant WORKER_TOKEN for a model worker or database secrets for a full CSV job.")
            return
    while r["state"] not in TERMINAL:
        if time() > r["deadline"]:
            finish(r, "expired", "Tracking expired. Check and end any remaining runtime at the provider.")
            break
        try:
            if r.get("url") and not r.get("stop_sent"):
                poll_worker(r)
                if r["state"] in TERMINAL:
                    break
            elif not remote and r["stop"]:
                finish(r, "ended", "Pairing closed. End any runtime in Colab.")
                break
        except Exception:
            with _lock:
                r.update(state="stopping" if r["stop"] else "unreachable",
                         message="Worker unreachable. Check the provider session.", metrics={})
        if remote and (not r.get("url") or r["stop"] or time() - r.get("checked", 0) > 45):
            try:
                status = kaggle.status(role, r["version"])
                r.update(checked=time(), provider_state=status)
                if status in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}:
                    finish(r, "failed" if status == "ERROR" else "ended", "Kaggle reports " + status.lower())
                    break
                if not r.get("url") and status == "RUNNING":
                    url, markers = kaggle.logs(role, r["version"])
                    r["events"] = markers
                    if url:
                        connect(r, url)
                with _lock:
                    if not r.get("url") and not r["stop"]:
                        r.update(state="connecting" if status == "RUNNING" else "queued",
                                 message="Waiting for verified notebook startup")
            except Exception:
                if not r.get("url") or r["stop"]:
                    r["message"] = "Waiting for Kaggle. Check the private notebook for progress or cancel there."
        r["wake"].wait(12 if r.get("url") else 7)
        r["wake"].clear()


def request_stop(r):
    r.update(stop=True, state="stopping", message="Stop requested. Use the provider to cancel during startup.")
    r["wake"].set()


def idle(role, state):
    with _lock:
        r = _runs.get(role)
        if (r and r.get("url") and r["state"] not in TERMINAL and not control.busy(role)
                and (r["auto_stop"] or state == "stopped")):
            request_stop(r)


control.on_idle(idle)


@router.get("/quota", dependencies=admin)
def quota():
    with _quota_lock:
        if time() - _quota.get("checked", 0) > 60:
            try:
                report = kaggle.quota()
                _quota.update(report, checked=time())
            except Exception:
                raise HTTPException(502, "Quota unavailable. Check Kaggle account and API access.") from None
        return dict(_quota)


def _devices(metrics):
    return [{key: device.get(key) for key in ("used", "total", "usage")}
            for device in (metrics.get("devices") or []) if isinstance(device, dict)]


def activity_snapshot(operator=False):
    """Read existing status only. Keep admin logs, worker URLs and credentials private."""
    from monitoring.activity import ROLES
    status = jobs.status()
    pipelines = {}
    with _lock:
        for role in ROLES:
            worker = _runs.get(role)
            item = pipelines[role] = dict(local=control.snapshot(role)["jobs"], worker=None, kaggle=None)
            if worker and not worker.get("prepare") and worker["state"] not in TERMINAL:
                item["worker"] = {k: worker.get(k) for k in ("provider", "state", "seen", "started")}
                if operator:
                    item["worker"]["devices"] = _devices(worker.get("metrics") or {})
    for key, latest in (("kaggle", status.get("job")), ("kaggle_b", status.get("secondary", {}).get("job"))):
        if not latest or latest["role"] not in pipelines:
            continue
        data = {k: latest.get(k) for k in ("dataset", "state", "result", "created", "started",
                                          "heartbeat", "finished", "confirmed")}
        metrics = latest.get("metrics") or {}
        data.update({k: metrics.get(k) for k in ("phase", "processed", "total", "staged", "batches")})
        if operator and not data["confirmed"]:
            data.update(cpu=metrics.get("cpu"), ram=metrics.get("ram"), devices=_devices(metrics))
        pipelines[latest["role"]][key] = data
    return pipelines, bool(status.get("error") or (status.get("full") and status.get("enabled") is None))


@router.get("/header")
def header(activity: bool = False):
    with _lock:
        visible = {role: dict(provider=r["provider"], state=r["state"])
                   for role, r in _runs.items() if not r.get("prepare") and r["state"] not in TERMINAL}
        for role, w in _manual.items():
            if role not in visible:
                visible[role] = dict(provider=w["provider"], state="ready")
    status = jobs.status()
    secondary = status.get("secondary", {})
    if activity:
        states = {role: [item["state"] for item in control.snapshot(role)["jobs"]]
                  for role in kaggle.NOTEBOOKS}
    for slot, job in (("a", status["job"]), ("b", secondary.get("job"))):
        if not job or job["confirmed"]:
            continue
        key = job["role"] if slot == "a" else "v2c_b"
        visible[key] = dict(provider="colab" if job.get("transport") == "colab" else "kaggle", state=job["state"])
        if activity:
            states[job["role"]].append(job["state"])
            visible[key].update(
                full_job=True, check_only=job.get("check_only", False),
                heartbeat=job.get("heartbeat"), gpu=bool((job.get("metrics") or {}).get("devices")))
    if activity:
        return dict(workers=visible, states=states, queue_unknown=bool(status.get("error")),
                    kaggle_enabled=True if secondary.get("enabled") else status.get("enabled"), now=time())
    return visible


class ManualWorker(BaseModel):
    provider: Literal["kaggle", "colab"] = "kaggle"
    role: Role
    url: str | None = Field(None, pattern=r"^https://[a-z0-9-]{1,63}\.trycloudflare\.com$")


@router.post("/manual", dependencies=admin)
def manual_worker(body: ManualWorker):
    """Attach a standalone notebook tunnel to the laptop process only."""
    if os.getenv("RENDER"):
        raise HTTPException(403, "Choose the local backend first.")
    role = body.role
    with _lock:
        if control.busy(role) or _submitting or (_runs.get(role, {}).get("state") not in TERMINAL | {None}):
            raise HTTPException(409, "Wait for this pipeline to finish.")
        if not body.url:
            if role in _manual:
                if _manual[role]["provider"] != body.provider:
                    raise HTTPException(409, "Disconnect from the attached provider.")
                release(_manual.pop(role))
            return {"attached": False}
        if role in _manual:
            raise HTTPException(409, "Disconnect the current URL first.")
        if not enabled(role) or not config.REMOTE_MODEL_TOKEN:
            raise HTTPException(409, "Enable this pipeline and configure REMOTE_MODEL_TOKEN locally.")
        worker = dict(provider=body.provider, role=role, run="", url=body.url)
        try:
            verify_pair(worker, body.url)
            worker["prior"] = install(worker, body.url)
        except Exception:
            raise HTTPException(422, "Check the tunnel, pipeline and matching WORKER_TOKEN in the notebook.") from None
        _manual[role] = worker
        return {"attached": True}


@router.get("", dependencies=admin)
def dashboard():
    roles = {}
    with _lock:
        for role in kaggle.NOTEBOOKS:
            r = _runs.get(role, {})
            info = {k: r[k] for k in ("provider", "state", "message", "metrics", "started", "seen",
                    "provider_state", "events", "ended", "startup", "version", "auto_stop", "minutes", "prepare") if k in r}
            link = "https://www.kaggle.com/code/" + kaggle.owner() + "/" + kaggle.slug(role)
            folder, nb_name, title = kaggle.NOTEBOOKS[role]
            paths = {prov: f"deploy/{folder}/{prov}_{nb_name}.ipynb" for prov in ("kaggle", "colab")}
            roles[role] = dict(info, **control.snapshot(role), enabled=enabled(role), manual=role in _manual,
                               manual_provider=_manual.get(role, {}).get("provider"),
                               notebook=link if kaggle.owner() else None, notebook_paths=paths, name=title)
    return dict(roles=roles, power=jobs.status(True), submitting="a" in _submitting, submitting_b="b" in _submitting,
                kaggle=kaggle.configured(), secret=bool(config.REMOTE_MODEL_TOKEN),
                callback=bool(callback()), render=bool(os.getenv("RENDER")), now=time())


@router.post("", dependencies=admin)
def command(body: Command):
    role, action = body.role, body.action
    if action in ("pause", "resume", "save-stop"):
        try:
            control.command(role, action)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"accepted": True}
    with _lock:
        r = _runs.get(role)
        active = r and r["state"] not in TERMINAL
        if action in ("auto", "stop"):
            if not active or r["prepare"]:
                raise HTTPException(409, "No managed run")
            if action == "stop":
                if control.busy(role):
                    raise HTTPException(409, "Use Save and stop during computation")
                request_stop(r)
            else:
                r.update(auto_stop=body.auto_stop)
            return {"accepted": True}
        if action != "download" and role in _manual:
            raise HTTPException(409, "Disconnect the manual model URL first.")
        if action != "download" and _submitting:
            raise HTTPException(409, "Wait for Kaggle CSV submission to finish.")
        if action == "start" or (action in ("prepare", "colab") and jobs.full()):
            power = jobs.status()
            if power.get("error") or power.get("enabled") is None:
                raise HTTPException(503, "Cannot verify Kaggle power. Check the database.")
            if any(job and not job["confirmed"] for job in
                   (power.get("job"), power.get("secondary", {}).get("job"))):
                raise HTTPException(409, "Wait for Kaggle to release the full CSV job.")
            if action == "start" and not power["enabled"] and not body.enable_power:
                raise HTTPException(409, "Kaggle power is off. Start the worker from Settings.")
        if action != "download":
            if active or control.busy(role):
                raise HTTPException(409, "This pipeline already has a session or job")
            if not enabled(role) and not (action == "prepare" and jobs.full() and jobs.available(role)):
                raise HTTPException(409, "This GPU route is disabled on this backend")
            if not config.REMOTE_MODEL_TOKEN and not (action == "prepare" and jobs.full()):
                raise HTTPException(409, "Set REMOTE_MODEL_TOKEN on the backend")
            if action != "colab" and not kaggle.configured():
                raise HTTPException(409, "Configure Kaggle credentials on the backend")
            if action == "start" and not power["enabled"]:
                if any(other.get("stop") and other["state"] not in TERMINAL and
                       other["provider"] == "kaggle" for other in _runs.values()):
                    raise HTTPException(409, "Wait for Kaggle shutdown before starting another worker.")
                try:
                    jobs.change_power(True)
                except SQLAlchemyError:
                    raise HTTPException(503, "Could not enable Kaggle. Check the database.") from None
        run = secrets.token_hex(24)
        if action in ("colab", "download"):
            if action == "colab" and not callback():
                raise HTTPException(409, "Set NEWSREC_DASHBOARD_URL to the reachable HTTPS backend")
            data = kaggle.notebook(role, "colab", run if action == "colab" else "",
                                   callback() if action == "colab" else "")
        if action != "download":
            now = time()
            r = _runs[role] = dict(role=role, provider="colab" if action == "colab" else "kaggle",
                                    run=run, state="waiting" if action == "colab" else "submitting",
                                    started=now, minutes=body.minutes, auto_stop=body.auto_stop,
                                    prepare=action == "prepare", stop=False, wake=Event(), pair_lock=Lock(),
                                    deadline=now + (body.minutes + 30) * 60)
            Thread(target=monitor, args=(r,), daemon=True, name="gpu-" + role).start()
        if action in ("colab", "download"):
            return Response(data, media_type="application/x-ipynb+json", headers={"Cache-Control": "no-store"})
    return {"accepted": True}


Worker = Literal["a", "b"]
Transport = Literal["auto", "direct", "relay", "colab"]


class Power(BaseModel):
    worker: Worker | None = None
    enabled: bool


class JobAction(BaseModel):
    worker: Worker = "a"
    id: str = Field(pattern=r"^[a-f0-9]{32}$")
    action: Literal["pause", "resume", "stop", "confirm-ended", "refresh"]


@router.post("/power", dependencies=admin)
def power(body: Power):
    if body.enabled and not kaggle.configured():
        raise HTTPException(409, "Configure Kaggle on this backend first.")
    try:
        with _lock:
            if not body.enabled and body.worker != "b":
                for r in _runs.values():
                    if r["provider"] == "kaggle" and not r["prepare"] and r["state"] not in TERMINAL:
                        request_stop(r)
                        if control.busy(r["role"]):
                            try:
                                control.command(r["role"], "save-stop")
                            except ValueError:
                                pass
            jobs.change_power(body.enabled, body.worker)
    except SQLAlchemyError:
        raise HTTPException(503, "Switch unconfirmed. Check the database and end sessions in Kaggle.") from None
    return {"accepted": True}


class AccessCheck(BaseModel):
    transport: Transport = "auto"
    worker: Worker = "a"
    role: Literal["v2c"]
    dataset: str = "v2c"
    generation: int = Field(ge=0)


@router.post("/jobs/check", dependencies=admin)
def check_database(body: AccessCheck):
    return _submit(body.role, body.dataset, 1, 10, body.generation, None, body.worker, body.transport)


@router.post("/jobs", dependencies=admin)
def start_job(file: UploadFile, role: Role = Form(...), dataset: str | None = Form(None, max_length=64),
              batch: int = Form(64, ge=1, le=512), minutes: int = Form(60, ge=15, le=720),
              generation: int = Form(..., ge=0), worker: Worker = Form("a"),
              queue_minutes: int | None = Form(None, ge=30, le=240),
              transport: Transport = Form("auto")):
    if dataset is None:
        dataset = "v2c" if role == "v2c" else "default"
    result = _submit(role, dataset, batch, minutes, generation, file, worker, transport, queue_minutes)
    if transport == "colab":
        from fastapi.responses import JSONResponse
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    return result


def _submit(role, dataset, batch, minutes, generation, file, worker, transport, queue_minutes=None):
    with _lock:
        if worker in _submitting or control.busy(role) or any(r["state"] not in TERMINAL for r in _runs.values()):
            raise HTTPException(409, "Finish existing jobs and notebook connections first.")
        # Reserve admission without blocking status or emergency power-off during staging.
        _submitting.add(worker)
    try:
        return jobs.submit(role, dataset, batch, minutes, generation, file, worker, transport, queue_minutes)
    except queue.Conflict as exc:
        raise HTTPException(409, str(exc)) from None
    except SQLAlchemyError:
        raise HTTPException(503, "Cannot stage this job. Check the database and refresh status.") from None
    finally:
        with _lock:
            _submitting.discard(worker)


@router.post("/jobs/control", dependencies=admin)
def job_control(body: JobAction):
    if not jobs.full():
        raise HTTPException(409, "Full jobs are disabled.")
    try:
        engine = jobs.database()
        if body.action == "refresh":
            with queue.tx(engine) as db:
                job = queue.latest(db, body.worker)
            if not job or job["id"] != body.id:
                raise HTTPException(409, "The selected job has changed. Refresh status.")
            return {"released": bool(job["confirmed"]) or jobs.reconcile(engine, job)}
        if body.action == "confirm-ended":
            with queue.tx(engine) as db:
                job = queue.latest(db, body.worker)
            if (not job or job["id"] != body.id or job["confirmed"] or job["version"] or job.get("transport") == "colab"
                    or job["command"] != "stop" or time() - job["created"].timestamp() < 60):
                raise HTTPException(409, "Only untracked submissions can be manually closed after one minute.")
            if job["claimed"]:
                jobs.close_ingestion(job)
            queue.finish(engine, body.id, "stopped", provider="ADMIN_CONFIRMED", worker=body.worker)
        else:
            queue.command(engine, body.id, "run" if body.action == "resume" else body.action, body.worker)
            if body.action == "stop" and jobs.managed_direct():
                v2c_direct.cleanup(engine, body.id, body.worker)
    except queue.Conflict as exc:
        raise HTTPException(409, str(exc)) from None
    except SQLAlchemyError:
        raise HTTPException(503, "Command unconfirmed. Check the private notebook.") from None
    return {"accepted": True}
