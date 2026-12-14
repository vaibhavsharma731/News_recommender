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


WORKERS = ("a", "b")
SLOTS = (*WORKERS, "aws")
DEFAULT_GPU_WAIT_MINUTES = 120
# Unqualified so the same cutoff applies to the relay join and the notebook claim.
CLAIM_DEADLINE_SQL = "created + queue_minutes * interval '1 minute'"


def scoped(sql, worker):
    """Keep the original direct writer's grants confined to A's mailbox."""
    if worker not in SLOTS:
        raise ValueError("Invalid Kaggle worker")
    return sql if worker == "a" else sql.replace("newsrec_", f"newsrec_{worker}_")


def sql_for(worker):
    return lambda statement: text(scoped(statement, worker))


def bootstrap(engine):
    with tx(engine) as db:
        db.execute(text("""CREATE TABLE IF NOT EXISTS public.newsrec_reservations (
            worker text PRIMARY KEY, run text NOT NULL, keys bytea NOT NULL)"""))
        for worker in SLOTS:
            db.execute(sql_for(worker)("""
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
          ALTER TABLE public.newsrec_runs ADD COLUMN IF NOT EXISTS transport text;
          ALTER TABLE public.newsrec_runs ADD COLUMN IF NOT EXISTS queue_minutes smallint NOT NULL DEFAULT 30;
          ALTER TABLE IF EXISTS public.newsrec_v2c_access
            ADD COLUMN IF NOT EXISTS opened boolean NOT NULL DEFAULT true;
          CREATE UNIQUE INDEX IF NOT EXISTS newsrec_one_run
            ON public.newsrec_runs ((1)) WHERE confirmed IS NULL;
          CREATE TABLE IF NOT EXISTS public.newsrec_payload (
            run text REFERENCES public.newsrec_runs(id) ON DELETE CASCADE,
            part integer, body bytea NOT NULL, PRIMARY KEY(run,part))
            """))


def power(db, lock=False, worker="a"):
    sql = "SELECT enabled, changed, generation FROM public.newsrec_power WHERE id=1"
    return dict(db.execute(sql_for(worker)(sql + (" FOR UPDATE" if lock else ""))).mappings().one())


def latest(db, worker="a"):
    row = db.execute(sql_for(worker)(
        "SELECT * FROM public.newsrec_runs ORDER BY created DESC LIMIT 1")).mappings().first()
    return dict(row, worker=worker) if row else None


def switch(engine, enabled, worker=None):
    # A legacy global Off must shut down both queues, including uploads in flight.
    targets = (worker,) if worker else (("a",) if enabled else WORKERS)
    with tx(engine) as db:
        if worker == "aws":
            # Off can race the serialized SageMaker create call.
            db.execute(text("SET LOCAL statement_timeout = '20s'"))
            db.execute(text("SET LOCAL lock_timeout = '18s'"))
        for slot in targets:
            sql = sql_for(slot)
            power(db, True, slot)
            db.execute(sql("""UPDATE public.newsrec_power SET enabled=:enabled, changed=now(),
                generation=generation+1 WHERE enabled<>:enabled"""), dict(enabled=enabled))
            if not enabled:
                db.execute(sql("UPDATE public.newsrec_runs SET command='stop' WHERE confirmed IS NULL"))
                db.execute(sql("DELETE FROM public.newsrec_payload"))


def reserved_keys(packed):
    return (bytes(packed[i:i+16]) for i in range(0, len(packed), 16))


def reserve(db, worker, fields, keys):
    # Both admissions hold A's power lock. A legacy in-flight run may have no manifest.
    for peer in SLOTS:
        if peer == worker:
            continue
        other = latest(db, peer)
        if (other and not other["confirmed"] and other["role"] == "v2c" and other["bytes"]
                and other["dataset"] == fields["dataset"]):
            packed = db.scalar(text("SELECT keys FROM public.newsrec_reservations WHERE run=:run"),
                               dict(run=other["id"]))
            if not packed:
                raise Conflict("Wait for the earlier V2-C job to finish before sharing its database.")
            if not keys.isdisjoint(reserved_keys(packed)):
                raise Conflict("These CSVs share article IDs. Choose disjoint files or wait for the other job.")
    db.execute(text("""INSERT INTO public.newsrec_reservations VALUES (:worker,:run,:keys)
        ON CONFLICT (worker) DO UPDATE SET run=excluded.run, keys=excluded.keys"""),
        dict(worker=worker, run=fields["id"], keys=b"".join(keys)))


def stage(engine, fields, stream, generation, worker="a", article_keys=None):
    sql = sql_for(worker)
    # Upload in one transaction. Take the switch lock only at admission, so Off
    # can revoke an upload even if it was turned back on during the transfer.
    with tx(engine) as db:
        if db.scalar(sql("SELECT count(*) FROM public.newsrec_runs WHERE confirmed IS NULL")):
            raise Conflict("Wait for the provider to confirm the previous shutdown.")
        db.execute(sql("""INSERT INTO public.newsrec_runs
            (id,role,dataset,target,split,batch,minutes,bytes,digest,transport,queue_minutes)
            VALUES (:id,:role,:dataset,:target,:split,:batch,:minutes,:bytes,:digest,:transport,:queue_minutes)"""),
            {"transport": None, "queue_minutes": 30, **fields})
        # Nonnegative parts hold CSV bytes. -1 authorizes this run only and
        # parts below -1 hold staged V2-C results. Stop deletes all three.
        if "relay_hash" in fields:
            db.execute(sql("INSERT INTO public.newsrec_payload VALUES (:id,-1,:relay_hash)"), fields)
        part = 0
        while chunk := stream.read(2**20):
            db.execute(sql("INSERT INTO public.newsrec_payload VALUES (:id,:part,:body)"),
                       dict(id=fields["id"], part=part, body=chunk))
            part += 1
        if article_keys and worker != "a":
            power(db, True, "a")
        gate = power(db, True, worker)
        if not gate["enabled"] or generation != gate["generation"]:
            raise Conflict("Power changed. Select Run again.")
        if article_keys:
            reserve(db, worker, fields, article_keys)


def command(engine, run, action, worker="a"):
    sql = sql_for(worker)
    with tx(engine) as db:
        if not db.execute(sql("""UPDATE public.newsrec_runs SET command=:action WHERE id=:id
            AND confirmed IS NULL AND finished IS NULL
            AND (:action='stop' OR (state='running' AND command<>'stop'))"""), dict(id=run, action=action)).rowcount:
            raise Conflict("Job is no longer controllable. Refresh its status.")
        if action == "stop":
            db.execute(sql("DELETE FROM public.newsrec_payload WHERE run=:id"), dict(id=run))


def claim(engine, run, role, worker="a"):
    sql = sql_for(worker)
    with tx(engine) as db:
        if not power(db, True, worker)["enabled"]:
            return None
        return db.execute(sql(f"""UPDATE public.newsrec_runs SET claimed=now(),heartbeat=now(),state='starting'
            WHERE id=:id AND role=:role AND command='run' AND claimed IS NULL AND finished IS NULL
            AND confirmed IS NULL AND now() < {CLAIM_DEADLINE_SQL} RETURNING *"""),
            dict(id=run, role=role)).mappings().first()


def download(engine, job, path, worker="a"):
    sql = sql_for(worker)
    digest = hashlib.sha256()
    with tx(engine) as db, path.open("wb") as output:
        parts = db.execution_options(stream_results=True, max_row_buffer=4).execute(sql(
            "SELECT body FROM public.newsrec_payload WHERE run=:id AND part>=0 ORDER BY part"), dict(id=job["id"]))
        for body, in parts:
            output.write(body)
            digest.update(body)
        parts.close()
    if path.stat().st_size != job["bytes"] or digest.hexdigest() != job["digest"]:
        raise ValueError("Incomplete CSV")
    with tx(engine) as db:
        db.execute(sql("DELETE FROM public.newsrec_payload WHERE run=:id"), dict(id=job["id"]))


def tick(engine, run, metrics, running, worker="a"):
    sql = sql_for(worker)
    with tx(engine) as db:
        return db.scalar(sql("""UPDATE public.newsrec_runs SET heartbeat=now(), metrics=CAST(:m AS jsonb),
            state=CASE WHEN :working AND state<>'publishing' THEN 'running' ELSE state END,
            started=CASE WHEN :working THEN coalesce(started,now()) ELSE started END
            WHERE id=:id AND confirmed IS NULL AND finished IS NULL
            RETURNING CASE WHEN (SELECT enabled FROM public.newsrec_power WHERE id=1)
                         THEN command ELSE 'stop' END"""),
            dict(id=run, working=running, m=json.dumps(metrics, allow_nan=False))) or "stop"


def finish(engine, run, result, metrics=None, provider=None, worker="a"):
    sql = sql_for(worker)
    # A worker exit and Kaggle releasing its accelerator are different events.
    with tx(engine) as db:
        db.execute(sql("""UPDATE public.newsrec_runs SET
            result=coalesce(result, CASE WHEN command='stop' AND :result='failed' THEN 'stopped' ELSE :result END),
            metrics=CASE WHEN command='stop' AND :result='failed' THEN metrics
                         ELSE coalesce(CAST(:m AS jsonb),metrics) END, finished=coalesce(finished,now()),
            state=CASE WHEN CAST(:p AS text) IS NULL THEN 'releasing' ELSE 'ended' END,
            confirmed=CASE WHEN CAST(:p AS text) IS NOT NULL THEN now() END, provider=coalesce(:p,provider)
            WHERE id=:id AND confirmed IS NULL"""),
            dict(id=run, result=result, m=json.dumps(metrics) if metrics else None, p=provider))
        db.execute(sql("DELETE FROM public.newsrec_payload WHERE run=:id"), dict(id=run))
        if provider is not None:
            db.execute(text("DELETE FROM public.newsrec_reservations WHERE run=:run"), dict(run=run))
