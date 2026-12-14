"""Single-use V2-C notebook bootstrap. Only the backend controls AWS ingress."""
import hashlib
import ipaddress
import logging
import os
import re
import secrets
from threading import Event, Thread

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from psycopg2 import sql
from psycopg2.extensions import encrypt_password
from sqlalchemy import text
from sqlalchemy.engine import URL

from api import kaggle_jobs as jobs
from api.v2c_relay import authorize, require
from db import kaggle_queue as queue

router = APIRouter()
log = logging.getLogger(__name__)
MARK = "NewsRec managed V2-C writer v1"
ACCESS = "public.newsrec_v2c_access"


def group():
    value = os.getenv("NEWSREC_KAGGLE_V2C_SG", "")
    require(re.fullmatch(r"sg-[a-f0-9]{17}", value), 503)
    return value


def aws(service):
    import boto3
    from botocore.config import Config
    return boto3.client(service, region_name=os.getenv("NEWSREC_AWS_REGION", "ap-south-1"),
                        config=Config(connect_timeout=2, read_timeout=4, retries={"max_attempts": 1}))


def validate_target(url):
    target = aws("rds").describe_db_instances(
        DBInstanceIdentifier=os.getenv("NEWSREC_RDS_INSTANCE_ID", "newsrec-demo"))["DBInstances"][0]
    groups = {r["VpcSecurityGroupId"] for r in target["VpcSecurityGroups"] if r["Status"] == "active"}
    if (group() not in groups or len(groups) < 2 or not target["PubliclyAccessible"]
            or target["Endpoint"]["Address"] != url.host
            or target["Endpoint"]["Port"] != (url.port or 5432)):
        raise ValueError("Direct RDS target mismatch")


def address(value):
    try:
        ip = ipaddress.IPv4Address(value)
        require(ip.is_global and not ip.is_multicast and not ip.is_reserved)
        return str(ip)
    except ValueError:
        raise HTTPException(422, "Expected a public IPv4 address.") from None


def ingress(row, allow):
    # Dedicated group. Revoke exactly the recorded TCP port and /32 even after
    # an ambiguous Create response or a restart between AWS and the DB commit.
    from botocore.exceptions import ClientError
    port = row["port"]
    entry = {"CidrIp": address(row["ip"]) + "/32"}
    if allow:
        entry["Description"] = "NewsRec V2-C " + row["run"]
    spec = [dict(IpProtocol="tcp", FromPort=port, ToPort=port, IpRanges=[entry])]
    ec2 = aws("ec2")
    try:
        action = ec2.authorize_security_group_ingress if allow else ec2.revoke_security_group_ingress
        action(GroupId=row["sg"], IpPermissions=spec)
    except ClientError as exc:
        if allow or exc.response["Error"]["Code"] != "InvalidPermission.NotFound":
            raise


def writer(engine):
    return "newsrec_v2c_writer_" + hashlib.sha256(engine.url.database.encode()).hexdigest()[:12]


def verify_role(cur, name):
    cur.execute("""SELECT shobj_description(oid,'pg_authid'), rolsuper OR rolcreaterole
                   OR rolcreatedb OR rolreplication OR rolbypassrls OR rolinherit
                   OR EXISTS(SELECT FROM pg_auth_members WHERE member=pg_roles.oid)
                   FROM pg_roles WHERE rolname=%s""", (name,))
    row = cur.fetchone()
    if row != (MARK, False):
        raise PermissionError("Unmanaged or privileged database role")


def provision(engine):
    name = writer(engine)
    role = sql.Identifier(name)
    with queue.tx(engine) as db:
        db.execute(text(f"""CREATE TABLE IF NOT EXISTS {ACCESS} (
            slot integer PRIMARY KEY CHECK (slot=1), run text UNIQUE NOT NULL,
            ip text NOT NULL, port integer NOT NULL, sg text NOT NULL, deadline timestamptz NOT NULL)"""))
        if db.scalar(text(f"SELECT count(*) FROM {ACCESS}")):
            raise HTTPException(409, "Wait for the previous V2-C network rule to close.")
        with db.connection.cursor() as cur:
            verify_role(cur, name)
            cur.execute("""SELECT has_function_privilege(
                'newsrec_v2c_admin.rotate_writer(text,timestamptz)', 'EXECUTE')""")
            if not cur.fetchone()[0]:
                raise PermissionError("Missing V2-C writer function permission")
            cur.execute(sql.SQL("""
                GRANT SELECT, UPDATE (changed) ON public.newsrec_power TO {role};
                GRANT SELECT, UPDATE ON public.newsrec_runs TO {role};
                GRANT SELECT, DELETE ON public.newsrec_payload TO {role}
            """).format(role=role))


def select_corpus(cur, name, run):
    """Scope the short-lived login to the queued destination while holding the job lock."""
    from live_pipline_v2.datasets import catalog
    cur.execute("SELECT dataset FROM public.newsrec_runs WHERE id=%s", (run,))
    dataset, = cur.fetchone()
    role = sql.Identifier(name)
    targets = {entry["id"]: entry["schema"] for entry in catalog(cur)}
    require(dataset in targets, 409)
    for key, schema in targets.items():
        if key != dataset or not jobs.v2c_checkpoints():
            cur.execute("SELECT to_regclass(%s)", (schema + ".build_checkpoints",))
            if cur.fetchone()[0]:
                cur.execute(sql.SQL("REVOKE ALL ON {}.build_checkpoints FROM {}").format(
                    sql.Identifier(schema), role))
        if key != dataset:
            cur.execute(sql.SQL("""
                REVOKE ALL ON SCHEMA {schema} FROM {role};
                REVOKE ALL ON {schema}.state, {schema}.articles, {schema}.postings FROM {role}
            """).format(role=role, schema=sql.Identifier(schema)))
    cur.execute(sql.SQL("""
        GRANT USAGE ON SCHEMA {schema} TO {role};
        GRANT SELECT, UPDATE ON {schema}.state TO {role};
        GRANT SELECT, INSERT, UPDATE ON {schema}.articles TO {role};
        GRANT SELECT, INSERT, DELETE ON {schema}.postings TO {role}
    """).format(role=role, schema=sql.Identifier(targets[dataset])))
    if jobs.v2c_checkpoints():
        from live_pipline_v2.checkpoints import provision
        provision(cur, targets[dataset], role)


def prepare(engine):
    try:
        validate_target(engine.url)
    except Exception:
        raise HTTPException(409, "Check the primary RDS endpoint and dedicated V2-C security group.") from None
    try:
        cleanup(engine)
        provision(engine)
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("V2-C writer setup failed (%s)", type(exc).__name__)
        raise HTTPException(409, "Check deploy/rds/setup_v2c_writer.sql and V2-C table ownership.") from None


def lock_job(db, run):
    require(queue.power(db, True)["enabled"], 403)
    require(db.scalar(text("""SELECT id FROM public.newsrec_runs WHERE id=:run AND role='v2c'
        AND command='run' AND claimed IS NULL AND finished IS NULL AND confirmed IS NULL
        AND created > now()-interval '30 minutes' FOR UPDATE"""), {"run": run}), 403)


def issue(engine, run, ip):
    # Persist the exact cleanup instructions before making an external change.
    with queue.tx(engine) as db:
        lock_job(db, run)
        require(db.execute(text("DELETE FROM public.newsrec_payload WHERE run=:run AND part=-1"),
                           {"run": run}).rowcount == 1, 403)
        db.execute(text(f"""INSERT INTO {ACCESS} SELECT 1,id,:ip,:port,:sg,
            created + minutes * interval '1 minute' FROM public.newsrec_runs
            WHERE id=:run AND created + minutes * interval '1 minute' > now()"""),
            dict(run=run, ip=ip, port=engine.url.port or 5432, sg=group()))
    name = writer(engine)
    password = secrets.token_urlsafe(36)
    with queue.tx(engine) as db:
        lock_job(db, run)
        row = db.execute(text(f"SELECT * FROM {ACCESS} WHERE run=:run FOR UPDATE"),
                         dict(run=run)).mappings().one()
        with db.connection.cursor() as cur:
            verify_role(cur, name)
            select_corpus(cur, name, run)
            verifier = encrypt_password(password, name, cur, algorithm="scram-sha-256")
            cur.execute("SELECT newsrec_v2c_admin.rotate_writer(%s,%s)", (verifier, row["deadline"]))
        ingress(row, True)
    # Never forward credentials or URL query parameters from the primary owner.
    return URL.create("postgresql+psycopg2", name, password, engine.url.host,
                      engine.url.port or 5432, engine.url.database).render_as_string(hide_password=False)


def cleanup(engine, run=None):
    """Revoke on provider release, Stop, Off or timeout. Retain failed work for retry."""
    with queue.tx(engine) as db:
        if not db.scalar(text("SELECT to_regclass('public.newsrec_v2c_access') IS NOT NULL")):
            return
        row = db.execute(text(f"""SELECT a.* FROM {ACCESS} a LEFT JOIN public.newsrec_runs r ON r.id=a.run
            WHERE a.run=:run OR a.deadline<=now() OR r.id IS NULL OR r.command='stop'
                OR r.finished IS NOT NULL OR r.confirmed IS NOT NULL
                OR NOT (SELECT enabled FROM public.newsrec_power WHERE id=1)
            FOR UPDATE OF a"""), dict(run=run)).mappings().first()
        if not row:
            return
        # An AWS outage must not keep the login usable.
        closed = True
        try:
            ingress(row, False)
        except Exception:
            closed = False
        with db.connection.cursor() as cur:
            name = writer(engine)
            verify_role(cur, name)
            cur.execute("SELECT newsrec_v2c_admin.rotate_writer(NULL,NULL)")
        if closed:
            db.execute(text(f"DELETE FROM {ACCESS} WHERE run=:run"), {"run": row["run"]})
    if not closed:
        raise HTTPException(503, "Writer disabled. Retrying V2-C network cleanup.")


def watch_access():
    stop = Event()

    def poll():
        while not stop.is_set():
            try:
                engine = jobs.database()
                if jobs.managed_direct():
                    cleanup(engine)
                with queue.tx(engine) as db:
                    active = [queue.latest(db, slot) for slot in queue.WORKERS]
                for job in active:
                    jobs.monitor(engine, job)
            except Exception as exc:
                log.warning("V2-C access cleanup will retry (%s)", type(exc).__name__)
            stop.wait(30)

    if jobs.full() and (jobs.managed_direct() or jobs.use_relay()):
        Thread(target=poll, daemon=True, name="v2c-access").start()
    return stop


@router.post("/jobs/v2c-direct", include_in_schema=False)
def bootstrap(request: Request):
    run = request.headers.get("X-NewsRec-Run", "")
    engine, _ = authorize(run, request.headers.get("X-NewsRec-Key", ""), direct=True)
    ip = address(request.headers.get("X-NewsRec-Address", ""))
    try:
        url = issue(engine, run, ip)
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("V2-C access setup failed (%s)", type(exc).__name__)
        cleanup(engine, run)
        raise HTTPException(503, "Could not enable the V2-C writer.") from None
    return JSONResponse({"url": url, "checkpoints": jobs.v2c_checkpoints()}, headers={"Cache-Control": "no-store"})
