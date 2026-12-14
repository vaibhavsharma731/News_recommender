"""Per-job V2-C HTTPS transport for Kaggle workers outside the RDS allowlist."""
import hashlib
import hmac
import io
import json
import os
import re
import zlib
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request, Response
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from api import kaggle_jobs as jobs
from db import kaggle_queue as queue
from deploy.kaggle_job import check_v2c
from live_pipline_v2.build import staged_rows
from live_pipline_v2.clustering import rebuild
from live_pipline_v2.ingestion import cursor, recipe, writer
from live_pipline_v2.storage import activate, check_recipe, check_writer, publish, timestamp

router = APIRouter()
MAX_BLOCK = 8 * 2**20


def require(condition, status=422):
    if not condition:
        raise HTTPException(status, "Invalid or inactive V2-C job request.")


def authorize(run, token, *, direct=False):
    require(jobs.full() and jobs.available("v2c") and (jobs.managed_direct() if direct else jobs.use_relay())
            and os.getenv("NEWSREC_V2C_ENABLED") == "1", 404)
    require(re.fullmatch("[a-f0-9]{32}", run) and re.fullmatch("[a-f0-9]{64}", token), 401)
    engine = jobs.database()
    with queue.tx(engine) as db:
        row = db.execute(text("""
            SELECT r.*, p.body FROM public.newsrec_runs r
            JOIN public.newsrec_payload p ON p.run=r.id AND p.part=-1
            WHERE r.id=:id AND r.role='v2c' AND NOT r.split AND r.finished IS NULL
              AND r.confirmed IS NULL AND r.command<>'stop'
              AND (SELECT enabled FROM public.newsrec_power WHERE id=1)
              AND now() < CASE WHEN r.claimed IS NULL THEN r.created + interval '30 minutes'
                               ELSE r.claimed + r.minutes * interval '1 minute' END
        """), dict(id=run)).mappings().first()
    key = ("direct:" if direct else "") + token
    require(row and hmac.compare_digest(bytes(row["body"]), hashlib.sha256(key.encode()).digest())
            and row["target"] == queue.fingerprint(engine.url), 403)
    return engine, row


def metrics(data):
    m = data.get("metrics", {})
    require(isinstance(m, dict) and len(json.dumps(m, allow_nan=False)) <= 8192)
    result = {k: m[k] for k in ("processed", "staged", "cpu", "ram", "batches", "uptime")
              if isinstance(m.get(k), (float, int))}
    for k in ("phase", "work", "error_type"):
        if isinstance(m.get(k), str):
            result[k] = m[k][:96]
    devices = m.get("devices", [])
    require(isinstance(devices, list) and len(devices) <= 8)
    result["devices"] = [dict(name=str(d.get("name", ""))[:64],
                              **{k: d[k] for k in ("used", "total", "usage")
                                 if isinstance(d.get(k), (float, int))})
                         for d in devices if isinstance(d, dict)]
    return result


def stage(engine, job, index, raw):
    require(0 <= index < job["bytes"] and raw and raw.endswith(b"\n")
            and 1 <= raw.count(b"\n") <= job["batch"])
    body = zlib.compress(raw, 1)
    with queue.tx(engine) as db:
        require(queue.power(db, True)["enabled"], 403)
        require(db.scalar(text("""SELECT id FROM public.newsrec_runs WHERE id=:id
            AND state='running' AND command<>'stop' AND finished IS NULL FOR UPDATE"""),
            dict(id=job["id"])), 409)
        db.execute(text("INSERT INTO public.newsrec_payload VALUES (:run,:part,:body)"),
                   dict(run=job["id"], part=-2-index, body=body))
    return {"accepted": index}


def commit(engine, job, data):
    """Publish all verified blocks and the success marker in the same transaction."""
    run = job["id"]
    parts, seen, staged = data["parts"], data["input"], data["staged"]
    require(all(type(v) is int for v in (parts, seen, staged))
            and 0 <= parts <= staged <= seen <= job["bytes"] and seen > 0)
    require(data["recipe"] == recipe() and re.fullmatch("[a-f0-9]{64}", data["digest"]))
    with queue.tx(engine) as db:
        require(db.execute(text("""UPDATE public.newsrec_runs SET state='publishing'
            WHERE id=:id AND command='run' AND state='running' AND finished IS NULL"""),
            dict(id=run)).rowcount, 409)
    digest = hashlib.sha256()
    changed = total = 0
    with writer(engine), cursor(engine, job["dataset"]) as cur:
        cur.execute("SET LOCAL lock_timeout='5s'")
        check_writer(cur, recipe())
        cur.execute("SELECT count(*) FROM public.newsrec_payload WHERE run=%s AND part < -1", (run,))
        require(cur.fetchone()[0] == parts)
        for index in range(parts):
            cur.execute("SELECT body FROM public.newsrec_payload WHERE run=%s AND part=%s",
                        (run, -2-index))
            block = cur.fetchone()
            require(block, 409)
            raw = zlib.decompress(block[0])
            digest.update(raw)
            rows = list(staged_rows(io.BytesIO(raw)))
            for row in rows:
                require(timestamp(row["date"]) <= datetime.now(timezone.utc)
                        and re.fullmatch("[a-f0-9]{64}", row["input_hash"]))
            total += len(rows)
            changed += publish(cur, rows, recipe())
        require(total == staged and digest.hexdigest() == data["digest"])
        summary = dict(input=seen, changed=changed, reused=seen-staged, clusters=rebuild(cur, "c"))
        activate(cur, create_index=False)
        # Stop and Off use the same lock order. If either won, roll back every row.
        cur.execute("SELECT enabled FROM public.newsrec_power WHERE id=1 FOR UPDATE")
        require(cur.fetchone()[0], 409)
        cur.execute("""UPDATE public.newsrec_runs SET result='completed', state='releasing',
            finished=clock_timestamp(), metrics=metrics || %s::jsonb
            WHERE id=%s AND state='publishing' AND command='run' AND finished IS NULL
              AND confirmed IS NULL AND clock_timestamp() < claimed + minutes * interval '1 minute'""",
                    (json.dumps(dict(summary, phase="Published V2-C corpus", processed=seen)), run))
        require(cur.rowcount, 409)
        cur.execute("DELETE FROM public.newsrec_payload WHERE run=%s", (run,))
    return summary


def dispatch(engine, job, action, index, raw):
    run = job["id"]
    if action == "claim":
        require(queue.claim(engine, run, "v2c"), 409)
        try:
            check_v2c(engine, job["dataset"])
        except Exception:
            queue.finish(engine, run, "failed", {"hint": "Check the V2-C corpus in Settings."})
            raise
        return {k: job[k] for k in ("id", "role", "dataset", "batch", "minutes", "bytes", "digest", "split")}
    require(job["claimed"], 409)
    check = queue.is_access_check(job)
    if action == "block" and not check:
        return stage(engine, job, index, raw)
    if action == "csv" and not check:
        require(index >= 0)
        with queue.tx(engine) as db:
            body = db.scalar(text("SELECT body FROM public.newsrec_payload WHERE run=:id AND part=:part"),
                             dict(id=run, part=index))
        require(body, 409)
        return Response(bytes(body), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})
    data = json.loads(raw)
    require(isinstance(data, dict))
    if action == "tick":
        return {"action": queue.tick(engine, run, metrics(data), data["running"] is True)}
    if action == "finish":
        result = data["result"]
        require(result in ("stopped", "failed") or (check and result == "completed"))
        queue.finish(engine, run, result, metrics(data))
        return {"closed": True}
    require(not check, 403)
    if action == "hashes":
        ids = data["ids"]
        require(data["recipe"] == recipe() and isinstance(ids, list) and 0 < len(ids) <= job["batch"]
                and all(isinstance(i, str) and 0 < len(i) <= 100 for i in ids))
        with cursor(engine, job["dataset"]) as cur:
            check_recipe(cur, recipe())
            cur.execute("SELECT id,input_hash FROM live_pipline_v2.articles WHERE id=ANY(%s)", (ids,))
            return cur.fetchall()
    if action == "publish":
        return commit(engine, job, data)
    raise HTTPException(404)


@router.post("/jobs/v2c-relay/{action}", include_in_schema=False)
async def relay(request: Request, action: str, index: int = 0):
    engine, job = await run_in_threadpool(authorize, request.headers.get("X-NewsRec-Run", ""),
                                         request.headers.get("X-NewsRec-Key", ""))
    limit = MAX_BLOCK if action == "block" else 512 * 1024 if action == "hashes" else 16384
    raw = bytearray()
    async for chunk in request.stream():
        require(len(raw) + len(chunk) <= limit, 413)
        raw.extend(chunk)
    try:
        return await run_in_threadpool(dispatch, engine, job, action, index, raw)
    except HTTPException:
        raise
    except (KeyError, TypeError, ValueError, OverflowError):
        raise HTTPException(422, "Invalid V2-C payload.") from None
    except Exception:
        raise HTTPException(503, "V2-C database operation failed.") from None
