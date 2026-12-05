"""
DatasetRepository — CRUD and schema isolation manager for NewsRec datasets.

Every user dataset has an isolated PostgreSQL schema.  ``public`` contains only
shared metadata and empty table templates; it is not a recommendation dataset.

Each schema contains its own:
  - articles
  - article_recommendations
  - ingestion_jobs

Shared across schemas in public:
  - datasets (metadata registry)
  - execution_records & execution_stages (centralised monitoring)
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy import text
from sqlalchemy.orm import Session

import config
from .connection import ensure_live_story_search, ensure_precompute_candidate_cache, resolve_schema, set_search_path
from .models import Dataset


def _slugify(text_val: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text_val.strip().lower())
    return slug.strip("_")[:30] or "dataset"


def _bytes_pretty(n_bytes: int) -> str:
    if n_bytes < 1024:
        return f"{n_bytes} B"
    elif n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.1f} KB"
    elif n_bytes < 1024 * 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.1f} MB"
    return f"{n_bytes / (1024 * 1024 * 1024):.2f} GB"


class DatasetRepository:
    """Manages datasets and schema-level isolation in PostgreSQL."""

    @staticmethod
    def precompute_strategy(db: Session, dataset_id: str) -> str:
        """Validate that precomputation targets the cached pipeline."""
        identity = DatasetRepository.get_dataset_identity(db, dataset_id)
        if not identity:
            raise ValueError(f"Dataset '{dataset_id}' not found.")
        if identity["pipeline_type"] != "cached":
            raise ValueError("Precomputation requires a cached dataset.")
        return "cached"

    @staticmethod
    def get_dataset_stats(db: Session, schema_name: str) -> Dict[str, Any]:
        """Calculates live row counts and disk storage usage for a given schema."""
        safe_schema = re.sub(r"[^a-zA-Z0-9_]", "", schema_name)
        stats = {
            "article_count": 0,
            "embedded_count": 0,
            "recommendation_count": 0,
            "total_bytes": 0,
            "size_pretty": "0 B",
        }
        try:
            # Check if articles table exists in schema
            table_exists = db.execute(
                text("SELECT to_regclass(:tbl)"),
                {"tbl": f"{safe_schema}.articles"}
            ).scalar()
            if not table_exists:
                return stats

            # 1. Row counts
            art_cnt = int(db.execute(text(f"SELECT count(*) FROM {safe_schema}.articles")).scalar() or 0)
            emb_cnt = int(db.execute(text(f"SELECT count(*) FROM {safe_schema}.articles WHERE embedding IS NOT NULL")).scalar() or 0)

            date_row = db.execute(text(f"""
                SELECT
                    (SELECT date FROM {safe_schema}.articles WHERE date IS NOT NULL ORDER BY date ASC LIMIT 1),
                    (SELECT date FROM {safe_schema}.articles WHERE date IS NOT NULL ORDER BY date DESC LIMIT 1)
            """)).fetchone()
            earliest_date = date_row[0].isoformat() if date_row and date_row[0] else None
            latest_date = date_row[1].isoformat() if date_row and date_row[1] else None

            rec_tbl_exists = db.execute(
                text("SELECT to_regclass(:tbl)"),
                {"tbl": f"{safe_schema}.article_recommendations"}
            ).scalar()
            rec_cnt = (
                int(db.execute(text(f"SELECT count(*) FROM {safe_schema}.article_recommendations")).scalar() or 0)
                if rec_tbl_exists else 0
            )

            last_job = None
            jobs_tbl_exists = db.execute(
                text("SELECT to_regclass(:tbl)"),
                {"tbl": f"{safe_schema}.ingestion_jobs"}
            ).scalar()
            if jobs_tbl_exists:
                jrow = db.execute(text(f"""
                    SELECT id, filename, status, completed_at, updated_at
                    FROM (
                        SELECT id, filename, status, updated_at AS completed_at, updated_at
                        FROM {safe_schema}.ingestion_jobs
                        WHERE status = 'completed'
                        ORDER BY updated_at DESC NULLS LAST, created_at DESC NULLS LAST
                        LIMIT 1
                    ) t
                """)).fetchone()
                if jrow:
                    last_job = {
                        "id": jrow[0],
                        "filename": jrow[1],
                        "status": jrow[2],
                        "completed_at": jrow[3].isoformat() if jrow[3] else None,
                    }

            stats["article_count"] = art_cnt
            stats["embedded_count"] = emb_cnt
            stats["embedding_coverage_pct"] = round((emb_cnt / art_cnt) * 100.0, 1) if art_cnt > 0 else None
            stats["recommendation_count"] = rec_cnt
            stats["earliest_date"] = earliest_date
            stats["latest_date"] = latest_date
            stats["last_completed_job"] = last_job

            # 2. Table sizes in this schema
            size_query = text("""
                SELECT COALESCE(SUM(pg_total_relation_size(c.oid)), 0)
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = :schema AND c.relkind = 'r'
            """)
            total_bytes = db.execute(size_query, {"schema": safe_schema}).scalar() or 0
            stats["total_bytes"] = int(total_bytes)
            stats["size_pretty"] = _bytes_pretty(int(total_bytes))
        except Exception as e:
            stats["error"] = str(e)

        return stats

    @staticmethod
    def list_datasets(db: Session, pipeline_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Lists all registered datasets with live storage, embedding, and recommendation metrics."""
        query = db.query(Dataset)
        if pipeline_type:
            query = query.filter(Dataset.pipeline_type == pipeline_type)
        datasets = query.order_by(Dataset.is_protected.desc(), Dataset.created_at.asc()).all()
        result = []
        for d in datasets:
            d_dict = d.to_dict()
            stats = DatasetRepository.get_dataset_stats(db, d.schema_name)
            d_dict.update(stats)
            result.append(d_dict)
        return result

    @staticmethod
    def get_dataset(db: Session, dataset_id: str) -> Optional[Dict[str, Any]]:
        """Finds a dataset by ID or schema_name and returns it with live statistics."""
        target = dataset_id.strip() if dataset_id else "default"
        if target == "default":
            ds = db.query(Dataset).filter(Dataset.pipeline_type == "cached").order_by(Dataset.created_at.asc()).first()
        else:
            ds = db.query(Dataset).filter((Dataset.id == target) | (Dataset.schema_name == target)).first()
        if not ds:
            return None
        d_dict = ds.to_dict()
        stats = DatasetRepository.get_dataset_stats(db, ds.schema_name)
        d_dict.update(stats)
        return d_dict

    @staticmethod
    def get_dataset_identity(db: Session, dataset_id: str) -> Optional[Dict[str, Any]]:
        """Hot-path lookup without row counts or pg_total_relation_size scans."""
        target = (dataset_id or "default").strip()
        if target == "default":
            ds = db.query(Dataset).filter(Dataset.pipeline_type == "cached").order_by(Dataset.created_at.asc()).first()
        else:
            ds = db.query(Dataset).filter((Dataset.id == target) | (Dataset.schema_name == target)).first()
        if not ds:
            return None
        return {"id": ds.id, "schema_name": ds.schema_name,
                "pipeline_type": ds.pipeline_type or "cached"}

    @staticmethod
    def create_dataset(
        db: Session,
        name: str,
        description: Optional[str] = None,
        dataset_id: Optional[str] = None,
        pipeline_type: str = "cached",
    ) -> Dict[str, Any]:
        """
        Creates a new isolated schema with exact clones of articles, article_recommendations,
        and ingestion_jobs tables, complete with vector(384) embeddings, constraints, and indexes.
        For pipeline_type='live', the article_recommendations table is omitted to save storage.
        """
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Dataset name cannot be empty.")

        if pipeline_type not in {"live", "cached"}:
            raise ValueError("Pipeline type must be cached or live.")
        clean_type = pipeline_type
        slug = _slugify(clean_name)
        hex_suffix = uuid.uuid4().hex[:6]
        schema_name = f"ds_{clean_type[:4]}_{slug}_{hex_suffix}"[:63]
        ds_id = dataset_id.strip() if dataset_id else f"{clean_type}_{slug}_{hex_suffix}"[:64]

        if db.query(Dataset).filter(Dataset.id == ds_id).first():
            raise ValueError(f"Dataset ID '{ds_id}' already exists.")

        try:
            # One transaction: a partial schema is never left registered or usable.
            db.execute(text(f"CREATE SCHEMA {schema_name}"))
            for table_name in ("articles", "ingestion_jobs"):
                db.execute(text(f"""
                    CREATE TABLE {schema_name}.{table_name} (
                        LIKE public.{table_name} INCLUDING DEFAULTS INCLUDING CONSTRAINTS
                    )
                """))
            db.execute(text(f"ALTER TABLE {schema_name}.articles ADD PRIMARY KEY (id)"))
            db.execute(text(f"ALTER TABLE {schema_name}.ingestion_jobs ADD PRIMARY KEY (id)"))

            # Common compact indexes. Cached datasets do not need corpus-sized
            # HNSW/GIN indexes because their live fallback uses the in-memory engine.
            for suffix, target in (
                ("articles_section_idx", "articles (section)"),
                ("articles_date_idx", "articles (date)"),
                ("articles_section_date_idx", "articles (section, date)"),
            ):
                db.execute(text(f"CREATE INDEX {suffix} ON {schema_name}.{target}"))

            if clean_type == "live":
                db.execute(text(f"CREATE INDEX articles_section_popular_idx ON {schema_name}.articles (section, page_views DESC NULLS LAST, date DESC, id)"))
                db.execute(text(f"CREATE INDEX articles_discovery_idx ON {schema_name}.articles (section, subsection, date DESC NULLS LAST, id)"))
                db.execute(text(f"CREATE INDEX articles_embedding_idx ON {schema_name}.articles USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)"))
                db.execute(text(f"CREATE INDEX articles_to_tsvector_idx ON {schema_name}.articles USING gin (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(description, '')))"))
                db.execute(text(f"CREATE INDEX articles_story_ids_idx ON {schema_name}.articles USING gin (story_identifiers)"))
                ensure_live_story_search(db, schema_name)
                db.execute(text(f"CREATE TABLE {schema_name}.article_links (source_article_id VARCHAR(100) NOT NULL, target_article_id VARCHAR(100) NOT NULL, created_at TIMESTAMPTZ DEFAULT now(), PRIMARY KEY (source_article_id, target_article_id))"))
                db.execute(text(f"CREATE INDEX article_links_target_idx ON {schema_name}.article_links (target_article_id, source_article_id)"))
            else:
                db.execute(text(f"""
                    CREATE TABLE {schema_name}.article_recommendations (
                        LIKE public.article_recommendations INCLUDING DEFAULTS INCLUDING CONSTRAINTS
                    )
                """))
                db.execute(text(f"ALTER TABLE {schema_name}.article_recommendations ADD PRIMARY KEY (id)"))
                db.execute(text(f"ALTER TABLE {schema_name}.article_recommendations ADD UNIQUE (article_id, rank)"))
                # Independent sequence removes cross-schema coupling to public.
                db.execute(text(f"CREATE SEQUENCE {schema_name}.article_recommendations_id_seq OWNED BY {schema_name}.article_recommendations.id"))
                db.execute(text(f"ALTER TABLE {schema_name}.article_recommendations ALTER COLUMN id SET DEFAULT nextval('{schema_name}.article_recommendations_id_seq'::regclass)"))
                db.execute(text(f"ALTER TABLE {schema_name}.article_recommendations ADD CONSTRAINT fk_{schema_name}_rec_article FOREIGN KEY (article_id) REFERENCES {schema_name}.articles(id) ON DELETE CASCADE"))
                db.execute(text(f"ALTER TABLE {schema_name}.article_recommendations ADD CONSTRAINT fk_{schema_name}_rec_recommended FOREIGN KEY (recommended_article_id) REFERENCES {schema_name}.articles(id) ON DELETE CASCADE"))
                db.execute(text(f"CREATE INDEX article_recommendations_article_id_idx ON {schema_name}.article_recommendations (article_id)"))
                db.execute(text(f"CREATE INDEX article_recommendations_recommended_article_id_idx ON {schema_name}.article_recommendations (recommended_article_id)"))
                db.execute(text(f"CREATE INDEX article_recommendations_article_id_rank_idx ON {schema_name}.article_recommendations (article_id, rank)"))
                ensure_precompute_candidate_cache(db, schema_name)

            new_ds = Dataset(
                id=ds_id, name=clean_name, schema_name=schema_name,
                pipeline_type=clean_type, description=description or "",
                pipeline_version=config.get_pipeline_version(), is_protected=False,
            )
            db.add(new_ds)
            db.commit()
            db.refresh(new_ds)
        except Exception:
            db.rollback()
            raise

        result = new_ds.to_dict()
        result.update(DatasetRepository.get_dataset_stats(db, schema_name))
        return result

    @staticmethod
    def delete_dataset(db: Session, dataset_id: str) -> bool:
        """
        Deletes an isolated experimental dataset and drops its PostgreSQL schema.
        Protected datasets are permanently protected.
        """
        target = dataset_id.strip()
        ds = db.query(Dataset).filter((Dataset.id == target) | (Dataset.schema_name == target)).first()
        if not ds:
            raise ValueError(f"Dataset '{target}' not found.")

        if ds.is_protected or ds.schema_name == "public":
            raise ValueError(f"Cannot delete protected dataset '{ds.name}' ({ds.schema_name}).")

        schema_to_drop = re.sub(r"[^a-zA-Z0-9_]", "", str(ds.schema_name or ""))
        if not schema_to_drop:
            raise ValueError("Invalid dataset schema.")

        # Prevent deleting while a background ingestion/embedding job is active
        jobs_tbl = db.execute(text("SELECT to_regclass(:tbl)"), {"tbl": f"{schema_to_drop}.ingestion_jobs"}).scalar()
        if jobs_tbl:
            active_cnt = db.execute(text(
                f"SELECT count(*) FROM {schema_to_drop}.ingestion_jobs WHERE status IN ('pending', 'processing')"
            )).scalar() or 0
            if active_cnt > 0:
                raise ValueError(f"Cannot delete dataset '{ds.name}' while an ingestion job is active.")

        # Preserve historical execution snapshots in public.execution_records
        try:
            with db.begin_nested():
                db.execute(text(
                    "UPDATE public.execution_records SET dataset_name = COALESCE(dataset_name, :name) "
                    "WHERE dataset_id = :did"
                ), {"name": ds.name, "did": ds.id})
        except Exception:
            pass

        # 1. Drop schema CASCADE
        db.execute(text(f"DROP SCHEMA IF EXISTS {schema_to_drop} CASCADE"))

        # 2. Remove registry entry
        db.delete(ds)
        db.commit()
        return True

    @staticmethod
    def clone_articles(
        db: Session,
        source_id: str,
        target_id: str,
        with_embeddings: bool = True,
        limit: Optional[int] = None,
    ) -> int:
        """
        Copies article records from one dataset schema to another without copying
        recommendations. Enables testing alternative recommendation algorithms
        on identical article corpus.
        """
        src_schema = resolve_schema(db, source_id)
        dst_schema = resolve_schema(db, target_id)

        if src_schema == dst_schema:
            raise ValueError("Source and target dataset schemas must be different.")

        emb_expr = "embedding" if with_embeddings else "NULL"
        limit_clause = f"LIMIT {int(limit)}" if limit is not None else ""

        insert_sql = text(f"""
            INSERT INTO {dst_schema}.articles (
                id, title, description, body, section, subsection, date, url, image,
                is_live, premium, page_views, unique_users, linked_ids, text_embed, text_bm25,
                text_rerank, embed_token_count, rerank_token_count, is_truncated,
                recipe_version, embedding, story_identifiers, story_terms, story_terms_text,
                story_events, story_election_years
            )
            SELECT
                id, title, description, body, section, subsection, date, url, image,
                is_live, premium, page_views, unique_users, linked_ids, text_embed, text_bm25,
                text_rerank, embed_token_count, rerank_token_count, is_truncated,
                recipe_version, {emb_expr}, story_identifiers, story_terms, story_terms_text,
                story_events, story_election_years
            FROM {src_schema}.articles
            ORDER BY date DESC NULLS LAST
            {limit_clause}
            ON CONFLICT (id) DO NOTHING
        """)
        res = db.execute(insert_sql)
        src_links = db.execute(text("SELECT to_regclass(:name)"), {"name": f"{src_schema}.article_links"}).scalar()
        dst_links = db.execute(text("SELECT to_regclass(:name)"), {"name": f"{dst_schema}.article_links"}).scalar()
        if src_links and dst_links:
            db.execute(text(f"""
                INSERT INTO {dst_schema}.article_links(source_article_id, target_article_id)
                SELECT l.source_article_id, l.target_article_id
                FROM {src_schema}.article_links l
                JOIN {dst_schema}.articles s ON s.id=l.source_article_id
                JOIN {dst_schema}.articles t ON t.id=l.target_article_id
                ON CONFLICT DO NOTHING
            """))
        db.commit()
        return res.rowcount or 0
