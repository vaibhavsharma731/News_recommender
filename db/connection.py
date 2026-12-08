"""
Database connection, session management, and extension initialization.
"""
import re
import os
import threading
import hashlib
from contextvars import ContextVar
from contextlib import contextmanager
from sqlalchemy.engine import make_url
from typing import Dict, Any, Generator, Optional, Union
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.exc import OperationalError
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

# Read Postgres connection details from environment variables
DB_USER = os.getenv("POSTGRES_USER", "postgres")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "news_recommender")

# Construct URL (or use direct DATABASE_URL if provided)
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# SQLAlchemy Base and Session Setup
Base = declarative_base()

try:
    engine = create_engine(
        DATABASE_URL,
        connect_args={"connect_timeout": 4},
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,  # checks liveness before giving connections
    )
except Exception as e:
    if os.getenv("NEWSREC_CACHED_DATABASE_URL"):
        raise RuntimeError("Invalid primary database configuration for split mode.") from e
    # Try fallback to standard postgresql://
    try:
        alt_url = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        engine = create_engine(alt_url, pool_pre_ping=True)
    except Exception as e2:
        engine = None
        print(f"[DB Warning] Could not initialize engine: {e2}")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset isolation across pooled connections
# ─────────────────────────────────────────────────────────────────────────────
# PostgreSQL's `SET search_path` is CONNECTION-scoped, but SQLAlchemy returns a
# connection to the pool after every commit. The next session can therefore
# inherit a different dataset's schema — which is how a live upload ended up
# writing its embeddings into `public`. Remember the intended schema per thread
# and re-apply it whenever the pool hands us a connection.
_schema_ctx = threading.local()


def _schema_for_thread() -> str:
    return getattr(_schema_ctx, "schema", "public")


# A request (and each worker it spawns) owns one physical database binding.
# Without a second DSN, existing installations retain their single database.
_cached_url = os.getenv("NEWSREC_CACHED_DATABASE_URL")
cached_engine = None
if _cached_url:
    cached_url = make_url(_cached_url)
    if cached_url.host and cached_url.host.endswith(".supabase.com"):
        if cached_url.port == 6543:
            raise RuntimeError("Use the Supabase session pooler on port 5432.")
        if cached_url.query.get("sslmode") not in ("require", "verify-ca", "verify-full"):
            cached_url = cached_url.update_query_dict({"sslmode": "require"})
    primary_url = engine.url
    if (cached_url.host, cached_url.port or 5432, cached_url.database) == (
        primary_url.host, primary_url.port or 5432, primary_url.database
    ):
        raise RuntimeError("Cached and live stores must use distinct databases.")
    cached_engine = create_engine(cached_url, pool_pre_ping=True, pool_size=3, max_overflow=2,
                                  connect_args={"connect_timeout": 4})
_store = ContextVar("newsrec_database", default="live")
_primary_session = sessionmaker(bind=engine) if engine is not None else None
_cached_session = sessionmaker(bind=cached_engine) if cached_engine is not None else None


def active_engine():
    return cached_engine if _store.get() == "cached" and cached_engine is not None else engine


def store_id(pool):
    if pool is None:
        return None
    url = pool.url
    address = repr((url.host, url.port, url.database, url.username))
    return hashlib.sha256(address.encode()).hexdigest()[:24]


def cached_store_id():
    return store_id(cached_engine)


def store_storage():
    """Report whole-database bytes, including catalog, indexes and TOAST data."""
    stores = {}
    for name, pool in (("primary", engine), ("supabase", cached_engine)):
        if pool is None:
            stores[name] = {"state": "unconfigured"}
            continue
        try:
            with pool.connect() as conn:
                used = conn.scalar(text("SELECT pg_database_size(current_database())"))
            stores[name] = {"state": "online", "used_bytes": int(used)}
        except Exception:
            stores[name] = {"state": "unreachable"}
    return stores


@contextmanager
def use_store(store):
    token = _store.set(store)
    try:
        yield
    finally:
        _store.reset(token)


def _routed_session(**kwargs):
    factory = _cached_session if _store.get() == "cached" else _primary_session
    return factory(**kwargs)


SessionLocal = _routed_session if cached_engine is not None else _primary_session


def _install_search_path(pool, secondary):
    @event.listens_for(pool, "checkout")
    def _apply_search_path_on_checkout(dbapi_conn, connection_record, connection_proxy=None):
        schema = _schema_for_thread()
        with dbapi_conn.cursor() as cur:
            extensions = ", extensions" if secondary else ""
            cur.execute(f'SET search_path TO "{schema}", public{extensions}')


if engine is not None:
    _install_search_path(engine, False)
if cached_engine is not None:
    _install_search_path(cached_engine, True)


def set_search_path(session_or_conn, schema: str = "public") -> str:
    """Set the target schema for this thread and for the current connection.

    The thread-local part is what survives commits and pool checkouts; the
    explicit SET makes the change immediate on a connection already checked out.
    Always call this before the first query on a new session.
    """
    safe_schema = re.sub(r"[^a-zA-Z0-9_]", "", str(schema or "public").strip()) or "public"
    _schema_ctx.schema = safe_schema
    extensions = ", extensions" if cached_engine is not None and active_engine() is cached_engine else ""
    session_or_conn.execute(text(f'SET search_path TO {safe_schema}, public{extensions}'))
    return safe_schema


def reset_search_path() -> None:
    """Return this thread to the shared public metadata schema."""
    _schema_ctx.schema = "public"


def resolve_schema(session_or_conn, dataset_id_or_schema: Optional[str] = None) -> str:
    """
    Resolves a dataset ID or schema name to a concrete PostgreSQL schema name.
    ``default`` is a compatibility alias for the oldest cached dataset.  ``public``
    remains addressable only as the shared metadata/template schema.
    """
    if dataset_id_or_schema == "public":
        return "public"
    target = (dataset_id_or_schema or "default").strip()
    try:
        if target == "default":
            row = session_or_conn.execute(text(
                "SELECT schema_name FROM public.datasets WHERE pipeline_type='cached' "
                "ORDER BY created_at ASC LIMIT 1"
            )).fetchone()
        else:
            row = session_or_conn.execute(
                text("SELECT schema_name FROM public.datasets WHERE id = :id OR schema_name = :id LIMIT 1"),
                {"id": target}
            ).fetchone()
        if row and row[0]:
            return str(row[0])
    except Exception:
        pass
    if cached_engine is not None:
        raise ValueError("Dataset is unavailable or unregistered in the selected database.")
    if target == "default":
        return "public"
    # Sanitize and fallback to clean identifier
    return re.sub(r"[^a-zA-Z0-9_]", "", target) or "public"


def get_db() -> Generator:
    """FastAPI dependency for obtaining a database session."""
    if active_engine() is None:
        raise RuntimeError("Database engine is not configured.")
    db = SessionLocal()
    try:
        set_search_path(db, "public")  # never inherit a dataset from the pooled connection
        yield db
    finally:
        db.close()
        reset_search_path()


def check_db_health() -> Dict[str, Any]:
    """
    Check if PostgreSQL is reachable and whether the pgvector extension is installed.
    """
    engine = active_engine()
    url = engine.url if engine is not None else None
    health = {
        "connected": False,
        "database": url.database if url is not None else DB_NAME,
        "host": url.host if url is not None else DB_HOST,
        "port": (url.port or 5432) if url is not None else DB_PORT,
        "user": url.username if url is not None else DB_USER,
        "store": "supabase" if engine is cached_engine and cached_engine is not None else "primary",
        "pgvector_ready": False,
        "tables_ready": False,
        "error": None,
    }
    if not engine:
        health["error"] = "SQLAlchemy engine not initialized"
        return health

    try:
        with engine.connect() as conn:
            # 1. Test basic connectivity
            conn.execute(text("SELECT 1"))
            health["connected"] = True

            # 2. Check if pgvector extension is available or installed
            try:
                result = conn.execute(
                    text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                ).fetchone()
                if result:
                    health["pgvector_ready"] = True
                else:
                    # Try to create extension if user has superuser privileges
                    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                    conn.commit()
                    health["pgvector_ready"] = True
            except Exception as ext_err:
                conn.rollback()
                health["pgvector_ready"] = False
                health["vector_warning"] = (
                    f"pgvector extension is not installed in PostgreSQL: {str(ext_err)}"
                )

            # 3. Check if articles table exists
            check_table = conn.execute(
                text(
                    "SELECT to_regclass('public.articles')"
                )
            ).scalar()
            health["tables_ready"] = bool(check_table)

    except OperationalError as op_err:
        health["error"] = f"Cannot connect to PostgreSQL at {health['host']}:{health['port']}. Is PostgreSQL running? Error: {op_err.orig if hasattr(op_err, 'orig') else str(op_err)}"
    except Exception as err:
        health["error"] = str(err)

    return health


# Columns added after the first release. `Base.metadata.create_all` only creates
# missing TABLES, never alters an existing one, so every new column is declared
# here once and applied idempotently at startup / ingestion.
_ADDED_COLUMNS = [
    # (table, column, SQL type, why it exists)
    ("article_recommendations", "rerank_score", "DOUBLE PRECISION",
     "raw cross-encoder score, so the reverse push can reuse it without re-scoring"),
    ("article_recommendations", "rank_raw", "INTEGER",
     "rank before boosts and MMR reordered the list"),
    ("article_recommendations", "boosted_score", "DOUBLE PRECISION",
     "relevance after boosts, before calibration - the value the ordering used"),
    ("article_recommendations", "pipeline_version", "VARCHAR(32)",
     "config fingerprint this row was scored under"),
    ("ingestion_jobs", "refreshed_articles", "INTEGER DEFAULT 0",
     "existing articles the reverse push refreshed in this upload"),
    ("ingestion_jobs", "pipeline_version", "VARCHAR(32)",
     "config fingerprint this job ran under"),
    ("articles", "embed_token_count", "INTEGER DEFAULT 0",
     "tokens actually sent to the embedder"),
    ("articles", "rerank_token_count", "INTEGER DEFAULT 0",
     "tokens actually sent to the cross-encoder"),
    ("articles", "is_truncated", "BOOLEAN DEFAULT FALSE",
     "the text was cut at the token budget"),
    ("articles", "recipe_version", "VARCHAR(32)",
     "text-composition recipe used for this row"),
    ("articles", "premium", "BOOLEAN DEFAULT FALSE",
     "paywalled/premium flag carried from the source CSV"),
    ("articles", "story_identifiers", "TEXT[] DEFAULT '{}'::text[]",
     "high-precision case/election identifiers for live story retrieval"),
    ("articles", "story_terms", "TEXT[] DEFAULT '{}'::text[]",
     "bounded distinctive entities and event terms"),
    ("articles", "story_terms_text", "TEXT",
     "indexable lexical form of story terms"),
    ("articles", "story_events", "TEXT[] DEFAULT '{}'::text[]",
     "coarse event stages used for eligibility and duplicate control"),
    ("articles", "story_election_years", "TEXT[] DEFAULT '{}'::text[]",
     "election identity conflict signal"),
    ("articles", "story_signal_version", "VARCHAR(32)",
     "story signal extraction version for resumable lexical backfill"),
    ("articles", "entity_signal_version", "VARCHAR(64)",
     "GLiNER entity extraction version for resumable entity backfill"),
    ("articles", "entity_extraction_status", "VARCHAR(24)",
     "pending | ok | no_entities | failed (empty is not a failure)"),
    ("articles", "entity_count", "INTEGER DEFAULT 0",
     "number of persisted GLiNER entities for this article"),
    ("articles", "entity_error", "TEXT",
     "last entity extraction error, never containing request bodies or credentials"),
    ("articles", "entity_extracted_at", "TIMESTAMPTZ",
     "when entities were last written for this article"),
    ("execution_records", "dataset_id", "VARCHAR(64) DEFAULT 'default'",
     "dataset this execution ran against"),
    ("datasets", "pipeline_type", "VARCHAR(32) DEFAULT 'cached'",
     "specifies whether dataset is cached precompute or live (embedding only)"),
    ("ingestion_jobs", "pipeline_type", "VARCHAR(32) DEFAULT 'cached'",
     "specifies whether ingestion was cached precompute or live embedding"),
    ("ingestion_jobs", "reverse_strategy", "VARCHAR(16) DEFAULT 'cached'",
     "cached-shortlist reverse updater provenance"),
]

_ADDED_INDEXES = [
    # "popular in <section>, within N days" filters on both columns, so a composite
    # index beats the section-only one that came with the first release.
    ("ix_articles_section_date", "ON articles (section, date)"),
    # Monitoring queries filter heavily on job_type, status, and created_at.
    ("ix_exec_records_job_type", "ON execution_records (job_type)"),
    ("ix_exec_records_status", "ON execution_records (status)"),
    ("ix_exec_records_created_at", "ON execution_records (created_at DESC)"),
    ("ix_exec_stages_record_id", "ON execution_stages (record_id)"),
    ("ix_exec_records_dataset_id", "ON execution_records (dataset_id)"),
    ("ix_datasets_pipeline_type", "ON datasets (pipeline_type)"),
    # Industrial Scale: HNSW graph index for sub-25ms vector search across 600k+ rows
    ("ix_articles_embedding_hnsw", "ON articles USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"),
    # Industrial Scale: GIN index on text expressions for sub-15ms lexical search
    ("ix_articles_fts", "ON articles USING gin (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(description, '')))"),
    ("ix_articles_story_ids", "ON articles USING gin (story_identifiers)"),
    ("ix_articles_story_terms", "ON articles USING gin (to_tsvector('simple', coalesce(story_terms_text, '')))"),
]


def ensure_article_columns(session_or_conn, schema: str) -> None:
    """Add late-arriving article columns to one dataset schema (idempotent).

    ``CREATE TABLE ... LIKE public.articles`` only clones whatever public had at
    that moment, so a schema created before a migration would miss the new
    columns.  This keeps dataset creation independent of startup ordering.
    """
    safe = re.sub(r"[^a-zA-Z0-9_]", "", str(schema or ""))
    if not safe:
        raise ValueError("Invalid schema name")
    for table, column, sql_type, _why in _ADDED_COLUMNS:
        if table == "articles":
            session_or_conn.execute(text(
                f"ALTER TABLE {safe}.{table} ADD COLUMN IF NOT EXISTS {column} {sql_type}"))


def ensure_precompute_candidate_cache(session_or_conn, schema: str) -> None:
    """Create the bounded candidate cache used by incremental reverse updates.

    It is deliberately separate from the published top-10 table.  A source keeps
    its full reranked shortlist, allowing a later reverse update to score only new
    directed pairs instead of retrieving and rebuilding the old shortlist.
    """
    safe = re.sub(r"[^a-zA-Z0-9_]", "", str(schema or ""))
    if not safe:
        raise ValueError("Invalid schema name")
    session_or_conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {safe}.recommendation_candidate_cache (
            article_id VARCHAR(100) NOT NULL,
            candidate_article_id VARCHAR(100) NOT NULL,
            bm25_score DOUBLE PRECISION NOT NULL,
            dense_score DOUBLE PRECISION NOT NULL,
            rerank_score DOUBLE PRECISION NOT NULL,
            bm25_rank INTEGER,
            dense_rank INTEGER,
            self_bm25 DOUBLE PRECISION,
            pipeline_version VARCHAR(32),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (article_id, candidate_article_id)
        )
    """))
    session_or_conn.execute(text(f"ALTER TABLE {safe}.recommendation_candidate_cache "
                                 "ADD COLUMN IF NOT EXISTS pair_revision varchar(64)"))
    session_or_conn.execute(text(
        f"CREATE INDEX IF NOT EXISTS recommendation_candidate_cache_source_idx "
        f"ON {safe}.recommendation_candidate_cache (article_id)"
    ))


def ensure_schema() -> bool:
    """Idempotent, lightweight migrations (safe on every startup and ingestion)."""
    engine = active_engine()
    if not engine:
        return False
    try:
        from . import models  # noqa: register models with Base
        with engine.begin() as conn:
            conn.execute(text('SET LOCAL search_path TO public, extensions'))
            Base.metadata.create_all(bind=conn)
    except Exception as e:
        print(f"[DB Schema] Table verification notice: {e}")

    statements = [f"ALTER TABLE public.{table} ADD COLUMN IF NOT EXISTS {column} {sql_type}"
                  for table, column, sql_type, _why in _ADDED_COLUMNS]
    statements += [f"CREATE INDEX IF NOT EXISTS {name} {target.replace('ON ', 'ON public.', 1)}"
                   for name, target in _ADDED_INDEXES]
    try:
        with engine.connect() as conn:
            for statement in statements:
                conn.execute(text(statement))
            conn.execute(text("ALTER TABLE public.datasets ALTER COLUMN pipeline_type SET DEFAULT 'cached'"))
            conn.execute(text("ALTER TABLE public.ingestion_jobs ALTER COLUMN pipeline_type SET DEFAULT 'cached'"))
            conn.execute(text("ALTER TABLE public.ingestion_jobs ALTER COLUMN reverse_strategy SET DEFAULT 'cached'"))
            conn.commit()
        ensure_dataset_schemas()
        reset_search_path()
        return True
    except Exception as e:
        print(f"[DB Schema] Could not ensure schema: {e}")
        return False


def ensure_live_story_search(db, schema: str) -> None:
    """Build the compact lexical index and install its write hooks in one transaction."""
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", schema):
        raise ValueError("Invalid live schema name")
    import config
    if config.BUILD_LIVE_BM25:
        from db.live_bm25 import ensure_live_bm25
        ensure_live_bm25(db, schema)
    search = f'{schema}.article_story_search'
    exists = text("SELECT to_regclass(:name) IS NOT NULL")
    if db.execute(exists, {"name": search}).scalar():
        return

    # Serialize first-time builders and exclude ingestion between the snapshot and
    # trigger installation. Normal SELECTs can continue throughout this build.
    db.execute(text(f"LOCK TABLE {schema}.articles IN SHARE ROW EXCLUSIVE MODE"))
    if db.execute(exists, {"name": search}).scalar():
        return
    # Count the positions PostgreSQL actually retained, including its per-lexeme cap.
    db.execute(text(f"""
        CREATE OR REPLACE FUNCTION {schema}.story_term_counts(tsvector) RETURNS jsonb
        LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
            SELECT coalesce(jsonb_object_agg(lexeme, cardinality(positions)), '{{}}'::jsonb)
            FROM unnest($1)
        $$
    """))
    has_title_desc = (db.execute(text("""
        SELECT count(*) FROM information_schema.columns
        WHERE table_schema = :s AND table_name = 'articles' AND column_name IN ('title', 'description')
    """), {"s": schema}).scalar() or 0) == 2

    if has_title_desc:
        db.execute(text(f"""
            CREATE TABLE {search} (
                id varchar(100) NOT NULL, section varchar(100), date timestamptz,
                document tsvector NOT NULL,
                weighted_document tsvector DEFAULT ''::tsvector,
                term_counts jsonb GENERATED ALWAYS AS ({schema}.story_term_counts(document)) STORED
            )
        """))
        db.execute(text(f"""
            INSERT INTO {search} (id, section, date, document, weighted_document)
            SELECT id, section, date,
                   to_tsvector('pg_catalog.simple', coalesce(story_terms_text, '')),
                   setweight(to_tsvector('pg_catalog.simple', coalesce(title, '')), 'A')
                   || setweight(to_tsvector('pg_catalog.simple', coalesce(description, '')), 'B')
                   || setweight(to_tsvector('pg_catalog.simple', coalesce(story_terms_text, '')), 'C')
            FROM {schema}.articles
        """))
        db.execute(text(f"ALTER TABLE {search} ADD PRIMARY KEY (id)"))
        db.execute(text(f"CREATE INDEX article_story_search_gin ON {search} USING gin (document)"))
        db.execute(text(f"CREATE INDEX article_story_search_weighted_gin ON {search} USING gin (weighted_document)"))
        db.execute(text(f"ANALYZE {search}"))
        db.execute(text(f"""
            CREATE OR REPLACE FUNCTION {schema}.sync_article_story_search() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                IF TG_OP = 'TRUNCATE' THEN
                    TRUNCATE TABLE {search};
                    RETURN NULL;
                ELSIF TG_OP = 'DELETE' THEN
                    DELETE FROM {search} WHERE id = OLD.id;
                    RETURN NULL;
                ELSIF TG_OP = 'UPDATE' THEN
                    IF (NEW.id, NEW.section, NEW.date, NEW.title, NEW.description, NEW.story_terms_text) IS NOT DISTINCT FROM
                       (OLD.id, OLD.section, OLD.date, OLD.title, OLD.description, OLD.story_terms_text) THEN
                        RETURN NULL;
                    END IF;
                    IF NEW.id <> OLD.id THEN
                        DELETE FROM {search} WHERE id = OLD.id;
                    END IF;
                END IF;
                INSERT INTO {search} (id, section, date, document, weighted_document)
                VALUES (
                    NEW.id, NEW.section, NEW.date,
                    to_tsvector('pg_catalog.simple', coalesce(NEW.story_terms_text, '')),
                    setweight(to_tsvector('pg_catalog.simple', coalesce(NEW.title, '')), 'A')
                    || setweight(to_tsvector('pg_catalog.simple', coalesce(NEW.description, '')), 'B')
                    || setweight(to_tsvector('pg_catalog.simple', coalesce(NEW.story_terms_text, '')), 'C')
                )
                ON CONFLICT (id) DO UPDATE
                SET section = EXCLUDED.section, date = EXCLUDED.date,
                    document = EXCLUDED.document, weighted_document = EXCLUDED.weighted_document;
                RETURN NULL;
            END;
            $$
        """))
        db.execute(text(f"DROP TRIGGER IF EXISTS sync_story_search ON {schema}.articles"))
        db.execute(text(f"""
            CREATE TRIGGER sync_story_search AFTER INSERT OR DELETE OR UPDATE OF id, section, date, title, description, story_terms_text
            ON {schema}.articles FOR EACH ROW EXECUTE FUNCTION {schema}.sync_article_story_search()
        """))
        db.execute(text(f"DROP TRIGGER IF EXISTS truncate_story_search ON {schema}.articles"))
        db.execute(text(f"""
            CREATE TRIGGER truncate_story_search AFTER TRUNCATE ON {schema}.articles
            FOR EACH STATEMENT EXECUTE FUNCTION {schema}.sync_article_story_search()
        """))
        return

    db.execute(text(f"""
        CREATE TABLE {search} (
            id varchar(100) NOT NULL, section varchar(100), date timestamptz, document tsvector NOT NULL,
            term_counts jsonb GENERATED ALWAYS AS ({schema}.story_term_counts(document)) STORED
        )
    """))
    db.execute(text(f"""
        INSERT INTO {search} (id, section, date, document)
        SELECT id, section, date, to_tsvector('pg_catalog.simple', coalesce(story_terms_text, ''))
        FROM {schema}.articles
    """))
    db.execute(text(f"ALTER TABLE {search} ADD PRIMARY KEY (id)"))
    db.execute(text(f"CREATE INDEX article_story_search_gin ON {search} USING gin (document)"))
    db.execute(text(f"ANALYZE {search}"))

    # Schema-qualified targets also cover INSERT ... SELECT during a dataset clone.
    db.execute(text(f"""
        CREATE FUNCTION {schema}.sync_article_story_search() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'TRUNCATE' THEN
                TRUNCATE TABLE {search};
                RETURN NULL;
            ELSIF TG_OP = 'DELETE' THEN
                DELETE FROM {search} WHERE id = OLD.id;
                RETURN NULL;
            ELSIF TG_OP = 'UPDATE' THEN
                IF (NEW.id, NEW.section, NEW.date, NEW.story_terms_text) IS NOT DISTINCT FROM
                   (OLD.id, OLD.section, OLD.date, OLD.story_terms_text) THEN
                    RETURN NULL;
                END IF;
                IF NEW.id <> OLD.id THEN
                    DELETE FROM {search} WHERE id = OLD.id;
                END IF;
            END IF;
            INSERT INTO {search} (id, section, date, document)
            VALUES (NEW.id, NEW.section, NEW.date, to_tsvector('pg_catalog.simple', coalesce(NEW.story_terms_text, '')))
            ON CONFLICT (id) DO UPDATE
            SET section = EXCLUDED.section, date = EXCLUDED.date, document = EXCLUDED.document;
            RETURN NULL;
        END;
        $$
    """))
    db.execute(text(f"""
        CREATE TRIGGER sync_story_search AFTER INSERT OR DELETE OR UPDATE OF id, section, date, story_terms_text
        ON {schema}.articles FOR EACH ROW EXECUTE FUNCTION {schema}.sync_article_story_search()
    """))
    db.execute(text(f"""
        CREATE TRIGGER truncate_story_search AFTER TRUNCATE ON {schema}.articles
        FOR EACH STATEMENT EXECUTE FUNCTION {schema}.sync_article_story_search()
    """))


def ensure_dataset_schemas() -> int:
    """Migrate every registered isolated schema without creating shared tables there."""
    engine = active_engine()
    if not engine:
        return 0
    migrated = 0
    with engine.begin() as conn:
        rows = conn.execute(text(
            "SELECT schema_name, pipeline_type FROM public.datasets WHERE schema_name <> 'public'"
        )).fetchall()
        for schema, pipeline_type in rows:
            safe = re.sub(r"[^a-zA-Z0-9_]", "", str(schema or ""))
            if not safe:
                continue
            tables = {r[0] for r in conn.execute(text(
                "SELECT table_name FROM information_schema.tables WHERE table_schema=:s"
            ), {"s": safe})}
            for table_name, column, sql_type, _why in _ADDED_COLUMNS:
                if table_name in tables and table_name in {"articles", "article_recommendations", "ingestion_jobs"}:
                    conn.execute(text(f"ALTER TABLE {safe}.{table_name} ADD COLUMN IF NOT EXISTS {column} {sql_type}"))

            common_indexes = (
                ("articles_section_idx", "articles (section)"),
                ("articles_date_idx", "articles (date)"),
                ("articles_section_date_idx", "articles (section, date)"),
            )
            if "articles" in tables:
                for name, target in common_indexes:
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS {name} ON {safe}.{target}"))
                if pipeline_type == "live":
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS articles_section_popular_idx ON {safe}.articles (section, page_views DESC NULLS LAST, date DESC, id)"))
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS articles_discovery_idx ON {safe}.articles (section, subsection, date DESC NULLS LAST, id)"))
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS articles_embedding_idx ON {safe}.articles USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)"))
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS articles_to_tsvector_idx ON {safe}.articles USING gin (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(description, '')))"))
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS articles_story_ids_idx ON {safe}.articles USING gin (story_identifiers)"))
                    ensure_live_story_search(conn, safe)
                    conn.execute(text(f"""
                        CREATE TABLE IF NOT EXISTS {safe}.article_links (
                            source_article_id VARCHAR(100) NOT NULL,
                            target_article_id VARCHAR(100) NOT NULL,
                            created_at TIMESTAMPTZ DEFAULT now(),
                            PRIMARY KEY (source_article_id, target_article_id)
                        )
                    """))
                    conn.execute(text(f"CREATE INDEX IF NOT EXISTS article_links_target_idx ON {safe}.article_links (target_article_id, source_article_id)"))
                    from db.entities import ensure_entity_table
                    ensure_entity_table(conn, safe)

            if "ingestion_jobs" in tables:
                if pipeline_type == "cached":
                    conn.execute(text(f"ALTER TABLE {safe}.ingestion_jobs ALTER COLUMN pipeline_type SET DEFAULT 'cached'"))
                    conn.execute(text(f"ALTER TABLE {safe}.ingestion_jobs ALTER COLUMN reverse_strategy SET DEFAULT 'cached'"))
                    conn.execute(text(f"UPDATE {safe}.ingestion_jobs SET pipeline_type='cached' WHERE pipeline_type IS NULL OR pipeline_type='precomputed'"))
                    conn.execute(text(f"UPDATE {safe}.ingestion_jobs SET reverse_strategy='cached' WHERE reverse_strategy IS NULL OR reverse_strategy='legacy'"))
                elif pipeline_type == "live":
                    conn.execute(text(f"ALTER TABLE {safe}.ingestion_jobs ALTER COLUMN pipeline_type SET DEFAULT 'live'"))
                    conn.execute(text(f"UPDATE {safe}.ingestion_jobs SET pipeline_type='live' WHERE pipeline_type IS NULL OR pipeline_type='precomputed'"))

            if pipeline_type == "cached" and "article_recommendations" in tables:
                seq = f"{safe}.article_recommendations_id_seq"
                conn.execute(text(f"CREATE SEQUENCE IF NOT EXISTS {seq}"))
                conn.execute(text(f"ALTER SEQUENCE {seq} OWNED BY {safe}.article_recommendations.id"))
                conn.execute(text(f"ALTER TABLE {safe}.article_recommendations ALTER COLUMN id SET DEFAULT nextval('{seq}'::regclass)"))
                max_id = conn.execute(text(f"SELECT COALESCE(MAX(id), 0) FROM {safe}.article_recommendations")).scalar() or 0
                if max_id:
                    conn.execute(text("SELECT setval(CAST(:seq AS regclass), :value, true)"), {"seq": seq, "value": max_id})
                ensure_precompute_candidate_cache(conn, safe)
            migrated += 1
    return migrated


def init_db():
    """
    Ensures the pgvector extension is created and all declared tables exist.
    """
    engine = active_engine()
    health = check_db_health()
    if not health["connected"]:
        print(f"[DB Init Error] Database connection failed: {health['error']}")
        return False

    with engine.connect() as conn:
        try:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
            print("[DB Init] 'vector' extension verified/created.")
        except Exception as e:
            print(f"[DB Init Notice] Note on pgvector: {e}")

    # Import models so Base has them registered before create_all
    from . import models  # noqa
    Base.metadata.create_all(bind=engine)
    if not ensure_schema():
        return False
    print("[DB Init] All database tables created successfully.")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("Testing PostgreSQL Connection & pgvector Setup...")
    print("=" * 60)
    res = check_db_health()
    for k, v in res.items():
        print(f"{k.ljust(18)}: {v}")
    print("=" * 60)
    if res["connected"]:
        print("Running table initialization...")
        init_db()
        print("Done!")
    else:
        print("Please check your .env settings or make sure PostgreSQL is running.")
