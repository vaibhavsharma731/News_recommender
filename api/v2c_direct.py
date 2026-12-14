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


def secondary_ready(db):
    # Existing installations keep B on HTTPS until its owner-only setup is applied.
    return db.scalar(text("""SELECT coalesce(has_function_privilege(
        to_regprocedure('newsrec_v2c_admin.rotate_writer_b(text,timestamptz)'), 'EXECUTE'), false)"""))


def rotation(worker):
    return {"a": "newsrec_v2c_admin.rotate_writer", "b": "newsrec_v2c_admin.rotate_writer_b"}[worker]


def writer(engine, worker="a"):
    prefix = {"a": "newsrec_v2c_writer_", "b": "newsrec_v2c_writer_b_"}[worker]
    return prefix + hashlib.sha256(engine.url.database.encode()).hexdigest()[:12]


def verify_role(cur, name):
    cur.execute("""SELECT shobj_description(oid,'pg_authid'), rolsuper OR rolcreaterole
                   OR rolcreatedb OR rolreplication OR rolbypassrls OR rolinherit
                   OR EXISTS(SELECT FROM pg_auth_members WHERE member=pg_roles.oid)
                   FROM pg_roles WHERE rolname=%s""", (name,))
    row = cur.fetchone()
    if row != (MARK, False):
        raise PermissionError("Unmanaged or privileged database role")


def provision(engine, worker):
    name = writer(engine, worker)
    access = queue.scoped(ACCESS, worker)
    role = sql.Identifier(name)
    with queue.tx(engine) as db:
        db.execute(text(f"""CREATE TABLE IF NOT EXISTS {access} (
            slot integer PRIMARY KEY CHECK (slot=1), run text UNIQUE NOT NULL,
            ip text NOT NULL, port integer NOT NULL, sg text NOT NULL, deadline timestamptz NOT NULL)"""))
        db.execute(text(f"ALTER TABLE {access} ADD COLUMN IF NOT EXISTS opened boolean NOT NULL DEFAULT true"))
        if db.scalar(text(f"SELECT count(*) FROM {access}")):
            raise HTTPException(409, "Wait for the previous V2-C network rule to close.")
        with db.connection.cursor() as cur:
            verify_role(cur, name)
            cur.execute("SELECT has_function_privilege(%s, 'EXECUTE')",
                        (rotation(worker) + "(text,timestamptz)",))
            if not cur.fetchone()[0]:
                raise PermissionError("Missing V2-C writer function permission")
            cur.execute(sql.SQL(queue.scoped("""
                GRANT SELECT, UPDATE (changed) ON public.newsrec_power TO {role};
                GRANT SELECT, UPDATE ON public.newsrec_runs TO {role};
                GRANT SELECT, DELETE ON public.newsrec_payload TO {role}
            """, worker)).format(role=role))


def select_corpus(cur, name, run, worker):
    """Scope the short-lived login to the queued destination while holding the job lock."""
    from live_pipline_v2.datasets import catalog
    cur.execute(queue.scoped("SELECT dataset FROM public.newsrec_runs WHERE id=%s", worker), (run,))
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


def prepare(engine, worker="a"):
    try:
        validate_target(engine.url)
    except Exception:
        raise HTTPException(409, "Check the primary RDS endpoint and dedicated V2-C security group.") from None
    try:
        cleanup(engine, worker=worker)
        provision(engine, worker)
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("V2-C writer setup failed (%s)", type(exc).__name__)
        raise HTTPException(409, "Check the worker setup in deploy/rds and V2-C table ownership.") from None


def lock_job(db, run, worker):
    require(queue.power(db, True, worker)["enabled"], 403)
    require(db.scalar(queue.sql_for(worker)("""SELECT id FROM public.newsrec_runs WHERE id=:run AND role='v2c'
        AND command='run' AND claimed IS NULL AND finished IS NULL AND confirmed IS NULL
        AND created > now()-interval '30 minutes' FOR UPDATE"""), {"run": run}), 403)


def shared_rule(db, row, worker):
    """Serialize changes to the same /32. Two Kaggle VMs can share one NAT."""
    db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:rule))"),
               dict(rule=f"newsrec:{row['sg']}:{row['ip']}:{row['port']}"))
    peer = queue.scoped(ACCESS, "b" if worker == "a" else "a")
    if not db.scalar(text("SELECT to_regclass(:peer) IS NOT NULL"), {"peer": peer}):
        return False
    return db.scalar(text(f"""SELECT EXISTS (SELECT 1 FROM {peer} WHERE sg=:sg AND ip=:ip
                           AND port=:port AND opened)"""), dict(row))


def issue(engine, run, ip, worker="a"):
    statement = queue.sql_for(worker)
    access = queue.scoped(ACCESS, worker)
    # Persist the exact cleanup instructions before making an external change.
    with queue.tx(engine) as db:
        lock_job(db, run, worker)
        require(db.execute(statement("DELETE FROM public.newsrec_payload WHERE run=:run AND part=-1"),
                           {"run": run}).rowcount == 1, 403)
        db.execute(statement(f"""INSERT INTO {ACCESS} (slot,run,ip,port,sg,deadline,opened) SELECT 1,id,:ip,:port,:sg,
            created + minutes * interval '1 minute',false FROM public.newsrec_runs
            WHERE id=:run AND created + minutes * interval '1 minute' > now()"""),
            dict(run=run, ip=ip, port=engine.url.port or 5432, sg=group()))
    name = writer(engine, worker)
    password = secrets.token_urlsafe(36)
    with queue.tx(engine) as db:
        lock_job(db, run, worker)
        row = db.execute(text(f"SELECT * FROM {access} WHERE run=:run FOR UPDATE"),
                         dict(run=run)).mappings().one()
        with db.connection.cursor() as cur:
            verify_role(cur, name)
            # Both slots change ACLs on the same corpus relations and may create
            # its first checkpoint table. Serialize this short setup, not inference.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('newsrec:v2c:writer-bootstrap'))")
            select_corpus(cur, name, run, worker)
            verifier = encrypt_password(password, name, cur, algorithm="scram-sha-256")
            cur.execute(f"SELECT {rotation(worker)}(%s,%s)", (verifier, row["deadline"]))
        if not shared_rule(db, row, worker):
            ingress(row, True)
        db.execute(text(f"UPDATE {access} SET opened=true WHERE run=:run"), dict(run=run))
    # Never forward credentials or URL query parameters from the primary owner.
    return URL.create("postgresql+psycopg2", name, password, engine.url.host,
                      engine.url.port or 5432, engine.url.database).render_as_string(hide_password=False)


def cleanup(engine, run=None, worker=None):
    """Attempt both revocations even when one AWS request fails."""
    errors = []
    for slot in ((worker,) if worker else queue.WORKERS):
        try:
            revoke(engine, run, slot)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[0]


def revoke(engine, run, worker):
    statement = queue.sql_for(worker)
    with queue.tx(engine) as db:
        if not db.scalar(statement("SELECT to_regclass('public.newsrec_v2c_access') IS NOT NULL")):
            return
        row = db.execute(statement(f"""SELECT a.* FROM {ACCESS} a LEFT JOIN public.newsrec_runs r ON r.id=a.run
            WHERE a.run=:run OR a.deadline<=now() OR r.id IS NULL OR r.command='stop'
                OR r.finished IS NOT NULL OR r.confirmed IS NOT NULL
                OR NOT (SELECT enabled FROM public.newsrec_power WHERE id=1)
            FOR UPDATE OF a"""), dict(run=run)).mappings().first()
        if not row:
            return
        # An AWS outage must not keep the login usable.
        shared = shared_rule(db, row, worker)
        closed = True
        try:
            if not shared:
                ingress(row, False)
        except Exception:
            closed = False
        with db.connection.cursor() as cur:
            name = writer(engine, worker)
            verify_role(cur, name)
            cur.execute(f"SELECT {rotation(worker)}(NULL,NULL)")
        if closed:
            db.execute(statement(f"DELETE FROM {ACCESS} WHERE run=:run"), {"run": row["run"]})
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


@router.post("/jobs/v2c-ready", include_in_schema=False)
def ready(request: Request):
    """Reject a cancelled batch session before it installs any dependencies."""
    route = request.headers.get("X-NewsRec-Route", "")
    require(route in ("direct", "direct-b", "relay", "relay-b"))
    authorize(request.headers.get("X-NewsRec-Run", ""), request.headers.get("X-NewsRec-Key", ""),
              direct=route.startswith("direct"), worker="b" if route.endswith("-b") else "a")
    return {"ready": True}


@router.post("/jobs/v2c-direct-b", include_in_schema=False)
@router.post("/jobs/v2c-direct", include_in_schema=False)
def bootstrap(request: Request):
    run = request.headers.get("X-NewsRec-Run", "")
    worker = "b" if request.url.path.endswith("-b") else "a"
    engine, _ = authorize(run, request.headers.get("X-NewsRec-Key", ""), direct=True, worker=worker)
    ip = address(request.headers.get("X-NewsRec-Address", ""))
    try:
        url = issue(engine, run, ip, worker)
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("V2-C access setup failed (%s)", type(exc).__name__)
        cleanup(engine, run, worker)
        raise HTTPException(503, "Could not enable the V2-C writer.") from None
    return JSONResponse({"url": url, "checkpoints": jobs.v2c_checkpoints()}, headers={"Cache-Control": "no-store"})
