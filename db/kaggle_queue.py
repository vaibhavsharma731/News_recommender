"""Postgres mailbox for one-shot Kaggle jobs. No API keys or DSNs in the queue."""
import hashlib
import json
from contextlib import contextmanager

from sqlalchemy import text


def fingerprint(url):
    target = (url.host, url.port or 5432, url.database)
    return hashlib.sha256(repr(target).encode()).hexdigest()


def is_access_check(job):
    # CSV admission requires a header and rows. Only the CPU check has no payload.
    return job["role"] == "v2c" and job["bytes"] == 0


class Conflict(Exception):
    pass


@contextmanager
def tx(engine):
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL lock_timeout = '3s'"))
        conn.execute(text("SET LOCAL statement_timeout = '10s'"))
        yield conn


def bootstrap(engine):
    with tx(engine) as db:
        db.execute(text("""
          CREATE TABLE IF NOT EXISTS public.newsrec_power (
            id integer PRIMARY KEY CHECK (id=1), enabled boolean NOT NULL DEFAULT false,
            changed timestamptz NOT NULL DEFAULT now(), generation bigint NOT NULL DEFAULT 0);
          INSERT INTO public.newsrec_power(id) VALUES (1) ON CONFLICT DO NOTHING;
          CREATE TABLE IF NOT EXISTS public.newsrec_runs (
            id text PRIMARY KEY, role text NOT NULL, dataset text NOT NULL,
            target text NOT NULL, split boolean NOT NULL, batch integer NOT NULL,
            minutes integer NOT NULL, bytes bigint NOT NULL, digest text NOT NULL,
            created timestamptz DEFAULT clock_timestamp(), version integer,
            state text DEFAULT 'submitting', command text DEFAULT 'run',
            provider text, claimed timestamptz, started timestamptz,
            heartbeat timestamptz, finished timestamptz, confirmed timestamptz,
            result text, metrics jsonb NOT NULL DEFAULT '{}');
          CREATE UNIQUE INDEX IF NOT EXISTS newsrec_one_run
            ON public.newsrec_runs ((1)) WHERE confirmed IS NULL;
          CREATE TABLE IF NOT EXISTS public.newsrec_payload (
            run text REFERENCES public.newsrec_runs(id) ON DELETE CASCADE,
            part integer, body bytea NOT NULL, PRIMARY KEY(run,part))
        """))


def power(db, lock=False):
    sql = "SELECT enabled, changed, generation FROM public.newsrec_power WHERE id=1"
    return dict(db.execute(text(sql + (" FOR UPDATE" if lock else ""))).mappings().one())


def latest(db):
    return db.execute(text("SELECT * FROM public.newsrec_runs ORDER BY created DESC LIMIT 1")).mappings().first()


def switch(engine, enabled):
    with tx(engine) as db:
        power(db, True)
        db.execute(text("""UPDATE public.newsrec_power SET enabled=:enabled, changed=now(),
            generation=generation+1 WHERE enabled<>:enabled"""), dict(enabled=enabled))
        if not enabled:
            db.execute(text("UPDATE public.newsrec_runs SET command='stop' WHERE confirmed IS NULL"))
            db.execute(text("DELETE FROM public.newsrec_payload"))


def stage(engine, fields, stream, generation):
    # Upload in one transaction. Take the switch lock only at admission, so Off
    # can revoke an upload even if it was turned back on during the transfer.
    with tx(engine) as db:
        if db.scalar(text("SELECT count(*) FROM public.newsrec_runs WHERE confirmed IS NULL")):
            raise Conflict("Wait for Kaggle to confirm the previous shutdown.")
        db.execute(text("""INSERT INTO public.newsrec_runs
            (id,role,dataset,target,split,batch,minutes,bytes,digest)
            VALUES (:id,:role,:dataset,:target,:split,:batch,:minutes,:bytes,:digest)"""), fields)
        # Nonnegative parts hold CSV bytes. -1 authorizes this run only and
        # parts below -1 hold staged V2-C results. Stop deletes all three.
        if "relay_hash" in fields:
            db.execute(text("INSERT INTO public.newsrec_payload VALUES (:id,-1,:relay_hash)"), fields)
        part = 0
        while chunk := stream.read(2**20):
            db.execute(text("INSERT INTO public.newsrec_payload VALUES (:id,:part,:body)"),
                       dict(id=fields["id"], part=part, body=chunk))
            part += 1
        gate = power(db, True)
        if not gate["enabled"] or generation != gate["generation"]:
            raise Conflict("Power changed. Select Run again.")


def command(engine, run, action):
    with tx(engine) as db:
        if not db.execute(text("""UPDATE public.newsrec_runs SET command=:action WHERE id=:id
            AND confirmed IS NULL AND finished IS NULL AND command<>'stop'
            AND (:action='stop' OR state='running')"""), dict(id=run, action=action)).rowcount:
            raise Conflict("Job is no longer controllable. Refresh its status.")
        if action == "stop":
            db.execute(text("DELETE FROM public.newsrec_payload WHERE run=:id"), dict(id=run))


def claim(engine, run, role):
    with tx(engine) as db:
        if not power(db, True)["enabled"]:
            return None
        return db.execute(text("""UPDATE public.newsrec_runs SET claimed=now(),heartbeat=now(),state='starting'
            WHERE id=:id AND role=:role AND command='run' AND claimed IS NULL AND finished IS NULL
            AND confirmed IS NULL AND created > now()-interval '30 minutes' RETURNING *"""),
            dict(id=run, role=role)).mappings().first()


def download(engine, job, path):
    digest = hashlib.sha256()
    with tx(engine) as db, path.open("wb") as output:
        parts = db.execution_options(stream_results=True, max_row_buffer=4).execute(text(
            "SELECT body FROM public.newsrec_payload WHERE run=:id AND part>=0 ORDER BY part"), dict(id=job["id"]))
        for body, in parts:
            output.write(body)
            digest.update(body)
        parts.close()
    if path.stat().st_size != job["bytes"] or digest.hexdigest() != job["digest"]:
        raise ValueError("Incomplete CSV")
    with tx(engine) as db:
        db.execute(text("DELETE FROM public.newsrec_payload WHERE run=:id"), dict(id=job["id"]))


def tick(engine, run, metrics, running):
    with tx(engine) as db:
        return db.scalar(text("""UPDATE public.newsrec_runs SET heartbeat=now(), metrics=CAST(:m AS jsonb),
            state=CASE WHEN :working AND state<>'publishing' THEN 'running' ELSE state END,
            started=CASE WHEN :working THEN coalesce(started,now()) ELSE started END
            WHERE id=:id AND confirmed IS NULL AND finished IS NULL
            RETURNING CASE WHEN (SELECT enabled FROM public.newsrec_power WHERE id=1)
                         THEN command ELSE 'stop' END"""),
            dict(id=run, working=running, m=json.dumps(metrics, allow_nan=False))) or "stop"


def finish(engine, run, result, metrics=None, provider=None):
    # A worker exit and Kaggle releasing its accelerator are different events.
    with tx(engine) as db:
        db.execute(text("""UPDATE public.newsrec_runs SET result=coalesce(result,:result),
            metrics=coalesce(CAST(:m AS jsonb),metrics), finished=coalesce(finished,now()),
            state=CASE WHEN CAST(:p AS text) IS NULL THEN 'releasing' ELSE 'ended' END,
            confirmed=CASE WHEN CAST(:p AS text) IS NOT NULL THEN now() END, provider=coalesce(:p,provider)
            WHERE id=:id AND confirmed IS NULL"""),
            dict(id=run, result=result, m=json.dumps(metrics) if metrics else None, p=provider))
        db.execute(text("DELETE FROM public.newsrec_payload WHERE run=:id"), dict(id=run))
