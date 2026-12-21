"""Independent V2-C schemas in the primary store. The original index keeps its name."""
import re

from psycopg2 import sql
from psycopg2.extensions import cursor as PgCursor

DEFAULT = "v2c"
BASE = "live_pipline_v2"
ID = r"^[a-z][a-z0-9_]{0,39}$"


def schema_for(dataset):
    if not isinstance(dataset, str) or not re.fullmatch(ID, dataset):
        raise ValueError("Use 1–40 lowercase letters, digits or underscores, starting with a letter.")
    return BASE if dataset == DEFAULT else f"{BASE}_{dataset}"


def scoped(cur, statement):
    # Only rewrite our SQL templates, never a parameter or an already-bound batch.
    schema = getattr(cur, "dataset_schema", BASE)
    if schema == BASE:
        return statement
    return statement.replace(BASE + ".", schema + ".").replace(
        "CREATE SCHEMA IF NOT EXISTS " + BASE + ";", "CREATE SCHEMA IF NOT EXISTS " + schema + ";")


class DatasetCursor(PgCursor):
    dataset_schema = BASE

    def execute(self, query, vars=None):
        if isinstance(query, str):
            query = scoped(self, query)
        return super().execute(query, vars)


def catalog(cur, *, counts=False):
    """Use an unscoped primary cursor. Existing installations need no migration."""
    cur.execute("""SELECT to_regclass('live_pipline_v2.state'),
                          to_regclass('public.newsrec_v2c_datasets')""")
    original, registry = cur.fetchone()
    rows = [(DEFAULT, "V2-C default", "")] if original else []
    if registry:
        cur.execute("""SELECT id,name,description FROM public.newsrec_v2c_datasets
                       WHERE to_regclass('live_pipline_v2_' || id || '.state') IS NOT NULL
                       ORDER BY name,id""")
        rows.extend(cur.fetchall())
    items = [dict(id=key, name=name, description=description, schema=schema_for(key))
             for key, name, description in rows]
    if counts and items:
        # A stopped or legacy build can have no snapshot. Count only committed
        # article rows in that case. The common published path stays constant-time.
        summary = sql.SQL("""SELECT %s, COALESCE(
                (SELECT (to_jsonb(s)->'snapshot'->>'articles')::bigint
                 FROM {schema}.state s WHERE singleton),
                (SELECT count(*) FROM {schema}.articles))""")
        cur.execute(sql.SQL(" UNION ALL ").join(
            summary.format(schema=sql.Identifier(item["schema"])) for item in items
        ), [item["id"] for item in items])
        counts_by_id = dict(cur.fetchall())
        for item in items:
            item["article_count"] = counts_by_id[item["id"]]
    return items


def registered(cur, dataset, *, archive=False):
    schema = schema_for(dataset)
    if dataset == DEFAULT and not archive:
        return True
    # Discover the optional table on the same round trip as registration.
    query = "SELECT has_table_privilege(to_regclass(%s), 'SELECT')" if archive else "SELECT true"
    args = [schema + ".archive_neighbors"] if archive else []
    if dataset != DEFAULT:
        query += " FROM public.newsrec_v2c_datasets WHERE id=%s AND to_regclass(%s) IS NOT NULL"
        args.extend([dataset, schema + ".state"])
    cur.execute(query, args)
    row = cur.fetchone()
    if archive:
        cur.archive_neighbors = bool(row and row[0])
    return bool(row)


def register(cur, dataset, name, description):
    """Called under the writer lock in the same transaction as schema preparation."""
    schema = schema_for(dataset)
    cur.execute("""CREATE TABLE IF NOT EXISTS public.newsrec_v2c_datasets (
        id text PRIMARY KEY CHECK (id <> 'v2c'), name text NOT NULL, description text NOT NULL)""")
    cur.execute("""SELECT to_regnamespace(%s) IS NOT NULL OR EXISTS
                   (SELECT FROM public.newsrec_v2c_datasets WHERE id=%s)""", (schema, dataset))
    if dataset == DEFAULT or cur.fetchone()[0]:
        return False
    cur.execute("INSERT INTO public.newsrec_v2c_datasets VALUES (%s,%s,%s)",
                (dataset, name, description))
    return True
