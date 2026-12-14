"""
Database Repository providing clean CRUD, recommendation persistence,
and ingestion job management.
"""
from typing import List, Optional, Dict, Any, Union
import re
from datetime import date as date_type, datetime, time as datetime_time, timedelta, timezone
from zoneinfo import ZoneInfo
import config
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import desc, func, or_, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .models import Article, ArticleRecommendation, IngestionJob
from src.scoring import parse_ids


LIVE_PUBLICATION_ZONE = ZoneInfo("Asia/Kolkata")


def publication_year_bounds(year, zone):
    return datetime(year, 1, 1, tzinfo=zone), datetime(year + 1, 1, 1, tzinfo=zone)


_LIVE_FILTERS = "AND (:exclude IS NULL OR id <> :exclude) AND (:section IS NULL OR section = :section)"


def _story_search_columns(db):
    """Read this schema's search layout once for the focused and relaxed queries."""
    return set(db.scalars(text("""
        SELECT attname FROM pg_catalog.pg_attribute
        WHERE attrelid = to_regclass(format('%I.article_story_search', current_schema()))
          AND attnum > 0 AND NOT attisdropped
    """)))


def live_lexical_query(db, query, *, year_filter="", rank_arms=None, use_weighted=False,
                       search_columns=None):
    """Build the lexical branch used by serving and EXPLAIN. Bind exclude, section and limit at execution."""
    params = {"q": query}
    if search_columns is None:
        search_columns = _story_search_columns(db)
    compact = "document" in search_columns
    has_weighted = use_weighted and "weighted_document" in search_columns
    if compact:
        source = "article_story_search"
        document = "weighted_document" if has_weighted else "document"
    else:
        source = "articles"
        document = "to_tsvector('simple', coalesce(story_terms_text, ''))"

    if compact and rank_arms and not has_weighted:
        params["arms"] = rank_arms
        params["vocab"] = sorted(set(re.findall("[a-z0-9]+", query)))
        # Rank every GIN match. For ranking, an arm containing an
        # absent word is false in every positional window of this document.
        # ts_rank_cd also counts positions of query words in *inactive* arms
        # when measuring gaps. Preserve these words in an impossible AND arm
        # with a known absent word. Thus both covers and gap lengths survive.
        return f"""
            WITH hits AS MATERIALIZED (
                SELECT id, date, ts_delete(document, ARRAY(
                    SELECT w FROM unnest(tsvector_to_array(document)) w
                    WHERE w <> ALL(CAST(:vocab AS text[]))
                )) AS doc
                FROM article_story_search
                WHERE document @@ to_tsquery('simple', :q) {_LIVE_FILTERS} {year_filter}
            ), inputs AS MATERIALIZED (
                -- ts_delete retains original positions. Templated articles often
                -- have identical query positions and can share one exact score.
                SELECT doc, tsvector_to_array(doc) AS words FROM (SELECT DISTINCT doc FROM hits) d
            ), arms AS MATERIALIZED (
                SELECT expr, ARRAY(SELECT (regexp_matches(expr, '[a-z0-9]+', 'g'))[1]) AS required
                FROM unnest(CAST(:arms AS text[])) expr
            ), reduced AS MATERIALIZED (
                SELECT g.words, (SELECT string_agg('(' || expr || ')', ' | ')
                                 FROM arms WHERE required <@ g.words) AS expr
                FROM (SELECT DISTINCT words FROM inputs) g
            ), queries AS MATERIALIZED (
                SELECT words, CASE
                    WHEN expr IS NULL OR length(expr) >= length(:q)
                        OR (extra IS NOT NULL AND absent IS NULL) THEN to_tsquery('simple', :q)
                    WHEN extra IS NULL THEN CAST(expr AS tsquery)
                    ELSE CAST(expr || ' | ((' || extra || ') & ' || absent || ')' AS tsquery)
                END AS query
                FROM reduced
                CROSS JOIN LATERAL (
                    SELECT string_agg(w, ' | ') AS extra FROM unnest(words) w
                    WHERE w <> ALL(tsvector_to_array(to_tsvector('simple', expr)))
                ) orphan
                CROSS JOIN LATERAL (
                    SELECT (SELECT w FROM unnest(CAST(:vocab AS text[])) w
                            WHERE NOT (w = ANY(words)) LIMIT 1) AS absent
                ) missing
            ), scores AS MATERIALIZED (
                SELECT doc, ts_rank_cd(doc, queries.query) AS score FROM inputs JOIN queries USING (words)
            )
            SELECT id, score FROM hits JOIN scores USING (doc)
            ORDER BY score DESC, date DESC NULLS LAST, id LIMIT :limit
        """, params

    matching = f"""SELECT id, date, {document} AS document FROM {source}
                   WHERE {document} @@ to_tsquery('simple', :q) {_LIVE_FILTERS} {year_filter}"""
    if compact and not any(operator in query for operator in ("(", ")", "&")):
        arms = query.split(" | ")
        words = list(dict.fromkeys(arm for arm in arms if re.fullmatch("[a-z0-9]+", arm)))
        phrases = [arm for arm in arms if arm not in words]
        if words:
            # For unweighted documents matching only singleton OR arms, each
            # matching position is a one-word cover, so rank_cd orders by count.
            # Keep that group's top k, plus every phrase match. PostgreSQL scores
            # the union with the original query, preserving ties across groups.
            counts = []
            for i, word in enumerate(words):
                key = f"word_{i}"
                params[key] = word
                counts.append(f"coalesce(CAST(term_counts ->> :{key} AS integer), 0)")
            params["words"] = " | ".join(words)
            word_filter = ""
            phrase_rows = ""
            if phrases:
                params["phrases"] = " | ".join(phrases)
                word_filter = "AND NOT (document @@ to_tsquery('simple', :phrases))"
                phrase_rows = f"""UNION ALL SELECT id, date, document FROM article_story_search
                    WHERE document @@ to_tsquery('simple', :phrases) {_LIVE_FILTERS} {year_filter}"""
            matching = f"""
                (SELECT id, date, document FROM article_story_search
                 WHERE document @@ to_tsquery('simple', :words) {word_filter} {_LIVE_FILTERS} {year_filter}
                 ORDER BY ({' + '.join(counts)}) DESC, date DESC NULLS LAST, id LIMIT :limit)
                {phrase_rows}
            """

    return f"""
        SELECT id, ts_rank_cd(document, to_tsquery('simple', :q)) AS score
        FROM ({matching}) AS candidates
        ORDER BY score DESC, date DESC NULLS LAST, id LIMIT :limit
    """, params


class ArticleRepository:
    """Encapsulates all PostgreSQL queries."""

    # ──────────────────────────────────────────────────────────────────────────
    # Article CRUD
    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def get_article(db: Session, article_id: str, model_version: str = "384d") -> Optional[Any]:
        return db.query(Article).filter(Article.id == article_id).first()

    @staticmethod
    def _article_filters(
        section=None, subsection=None, search=None, year=None, title=None,
        date_from=None, date_to=None, year_zone=timezone.utc,
    ):
        """Build the single filter set shared by article counts and listings."""
        filters = []
        if section:
            filters.append(Article.section == str(section))
        if subsection:
            filters.append(Article.subsection == str(subsection))
        if search:
            # Match the existing live-schema GIN expression. Prefix lexemes keep
            # type-ahead discovery useful without a corpus-wide ILIKE scan.
            terms = re.findall(r"[a-z0-9]+", str(search).casefold())
            if terms:
                document = func.to_tsvector(
                    "english",
                    func.coalesce(Article.title, "") + " " + func.coalesce(Article.description, ""),
                )
                filters.append(document.op("@@")(
                    func.to_tsquery("english", " & ".join(f"{term}:*" for term in terms))
                ))
        if title:
            filters.append(Article.title.icontains(title, autoescape=True))
        if year:
            start, end = publication_year_bounds(year, year_zone)
            filters.extend([Article.date >= start, Article.date < end])
        if date_from:
            start = date_from
            if isinstance(start, date_type) and not isinstance(start, datetime):
                start = datetime.combine(start, datetime_time.min, tzinfo=year_zone)
            filters.append(Article.date >= start)
        if date_to:
            end = date_to
            if isinstance(end, date_type) and not isinstance(end, datetime):
                end = datetime.combine(end + timedelta(days=1), datetime_time.min, tzinfo=year_zone)
            filters.append(Article.date < end)
        return filters

    @staticmethod
    def count_articles(
        db: Session, model_version: str = "384d", section: Optional[str] = None,
        subsection: Optional[str] = None, search: Optional[str] = None,
        year: Optional[int] = None, title: Optional[str] = None,
        date_from=None, date_to=None, year_zone=timezone.utc,
    ) -> int:
        filters = ArticleRepository._article_filters(
            section, subsection, search, year, title, date_from, date_to, year_zone
        )
        return db.query(func.count(Article.id)).filter(*filters).scalar() or 0

    @staticmethod
    def count_embedded_articles(db: Session) -> int:
        return db.query(func.count(Article.id)).filter(Article.embedding.isnot(None)).scalar() or 0

    @staticmethod
    def list_articles(
        db: Session,
        limit: int = 50,
        offset: int = 0,
        section: Optional[str] = None,
        subsection: Optional[str] = None,
        search: Optional[str] = None,
        model_version: str = "384d",
        year: Optional[int] = None,
        title: Optional[str] = None,
        random_order: bool = False,
        sort: str = "newest",
        date_from=None,
        date_to=None,
        year_zone=timezone.utc,
    ) -> List[Any]:
        filters = ArticleRepository._article_filters(
            section, subsection, search, year, title, date_from, date_to, year_zone
        )
        query = db.query(Article).filter(*filters)
        if random_order:
            # Sort narrow IDs, then hydrate only the requested sample.
            sample = db.query(Article.id).filter(*filters).order_by(func.random()).limit(limit)
            return db.query(Article).filter(Article.id.in_(sample)).all()
        ordering = (
            (Article.date.asc().nulls_last(), Article.id.asc())
            if sort == "oldest"
            else (Article.date.desc().nulls_last(), Article.id.asc())
        )
        return query.order_by(*ordering).offset(offset).limit(limit).all()

    @staticmethod
    def article_years(db: Session, zone_name: str = "UTC") -> List[int]:
        """Years with dated stories; archive navigation is intentionally cheap and bounded."""
        rows = db.query(func.extract("year", func.timezone(zone_name, Article.date))).filter(Article.date.isnot(None)).distinct().all()
        return sorted((int(row[0]) for row in rows if row[0]), reverse=True)

    @staticmethod
    def list_articles_ranked_by_confidence(
        db: Session,
        limit: int = 50,
        offset: int = 0,
        section: Optional[str] = None,
        subsection: Optional[str] = None,
        model_version: str = "384d",
        search=None, year=None, title=None, date_from=None, date_to=None,
        year_zone=timezone.utc,
    ) -> List[Any]:
        """
        List articles ordered by how CONFIDENT their precomputed recommendations are.
        """
        confidence = func.coalesce(func.avg(ArticleRecommendation.score), 0.0).label("confidence")
        rec_count = func.count(ArticleRecommendation.id).label("rec_count")

        query = db.query(Article).outerjoin(
            ArticleRecommendation, ArticleRecommendation.article_id == Article.id
        )
        query = query.filter(*ArticleRepository._article_filters(
            section, subsection, search, year, title, date_from, date_to, year_zone
        ))
        return (
            query.group_by(Article.id)
            .order_by(desc(confidence), desc(rec_count), desc(Article.date).nulls_last(), Article.id)
            .offset(offset)
            .limit(limit)
            .all()
        )

    @staticmethod
    def get_sections(db: Session, model_version: str = "384d") -> List[str]:
        results = db.query(Article.section).distinct().filter(Article.section.isnot(None)).all()
        return sorted([r[0] for r in results if r[0]])

    @staticmethod
    def get_section_facets(db: Session) -> Dict[str, Any]:
        """Return dataset-scoped section/subsection values with one compact query."""
        rows = (
            db.query(Article.section, Article.subsection)
            .filter(or_(Article.section.isnot(None), Article.subsection.isnot(None)))
            .distinct()
            .all()
        )
        mapping: Dict[str, set] = {}
        all_subsections = set()
        for raw_section, raw_subsection in rows:
            section = str(raw_section or "").strip()
            subsection = str(raw_subsection or "").strip()
            if section:
                mapping.setdefault(section, set())
                if subsection:
                    mapping[section].add(subsection)
            if subsection:
                all_subsections.add(subsection)
        return {
            "sections": sorted(mapping, key=str.casefold),
            "subsections": sorted(all_subsections, key=str.casefold),
            "section_subsections": {
                section: sorted(values, key=str.casefold)
                for section, values in sorted(mapping.items(), key=lambda item: item[0].casefold())
            },
        }

    @staticmethod
    def get_trending_in_section(
        db: Session,
        section: str,
        exclude_ids: List[str] = (),
        ref_date=None,
        window_days: float = 7.0,
        limit: int = 5,
        model_version: str = "384d",
    ) -> List[Any]:
        """
        Popular stories from one section, for the graceful-degradation list.
        """
        query = db.query(Article).filter(Article.section == section)
        ids = [str(i) for i in exclude_ids if i]
        if ids:
            query = query.filter(Article.id.notin_(ids))
        if ref_date is not None:
            query = query.filter(
                Article.date >= ref_date - timedelta(days=window_days),
                Article.date <= ref_date + timedelta(days=window_days),
            )
        return (
            query.order_by(
                desc(Article.page_views).nulls_last(),
                desc(Article.date).nulls_last(),
                Article.id,
            )
            .limit(limit)
            .all()
        )

    @staticmethod
    def live_section_reading(db, section, exclude_ids, as_of, year, limit, embedding):
        # Consider a bounded popular pool so sparse year/section filters still fill
        # the list. Compare its stored vectors only when the source has one.
        pool = db.query(Article.id, Article.title, Article.url, Article.section, Article.date,
                        Article.page_views, Article.embedding).filter(
            Article.section == section, Article.date <= as_of, Article.id.notin_(exclude_ids)
        )
        if year:
            start, end = publication_year_bounds(year, LIVE_PUBLICATION_ZONE)
            pool = pool.filter(Article.date >= start, Article.date < end)
        pool = pool.order_by(Article.page_views.desc().nulls_last(), Article.date.desc(),
                             Article.id).limit(max(config.LIVE_CANDIDATE_LIMIT, limit)).subquery()
        cols = pool.c
        query = db.query(cols.id, cols.title, cols.url, cols.section, cols.date, cols.page_views)
        if embedding is not None:
            query = query.order_by(cols.embedding.cosine_distance(embedding).asc().nulls_last())
        return query.order_by(cols.page_views.desc().nulls_last(), cols.date.desc(), cols.id).limit(limit).all()

    @staticmethod
    def corpus_rows(arts: List[Article], camel_keys: bool = False) -> List[dict]:
        """
        ORM articles -> plain rows for the retrieval engines.

        Used by BOTH corpus loaders (ingestion pipeline and live engine reload) so
        a field can never be mapped one way in one place and another way in the
        other. ``camel_keys`` matches the CSV column names the Recommender
        DataFrame uses (``pageViews``); the pipeline works in snake_case.
        """
        rows = []
        for a in arts:
            row = {
                "id": str(a.id),
                "title": str(a.title),
                "description": str(a.description or ""),
                "body": str(a.body or ""),
                "section": str(a.section or ""),
                "subsection": str(a.subsection or ""),
                "date": a.date,
                "url": str(a.url or ""),
                "image": str(a.image or ""),
                "is_live": bool(a.is_live),
                "premium": bool(a.premium),
                "linked_ids": parse_ids(a.linked_ids),
                "text_embed": a.text_embed or f"{a.title}. {a.description or ''}",
                "text_bm25": a.text_bm25 or f"{a.title}. {a.title}. {a.title}. {a.description or ''}. {a.body or ''}",
                "text_rerank": a.text_rerank or f"{a.title}. {a.description or ''}.",
            }
            views, users = int(a.page_views or 0), int(a.unique_users or 0)
            if camel_keys:
                row["pageViews"], row["uniqueUsers"] = views, users
                row["created_at"] = a.created_at.isoformat() if a.created_at else ""
            else:
                row["page_views"], row["unique_users"] = views, users
            rows.append(row)
        return rows

    @staticmethod
    def bulk_upsert_articles_fast(db: Session, rows: List[dict], chunk: int = 500, *, commit: bool = True):
        """Upsert articles and links. Pass commit=False to publish accompanying signals atomically."""
        if not rows:
            return
        from src.story_signals import extract_story_signals
        for row in rows:
            if "story_identifiers" not in row:
                signals = extract_story_signals(row.get("title", ""), row.get("description", ""), row.get("body", ""))
                row.update({
                    "story_identifiers": signals["identifiers"], "story_terms": signals["terms"],
                    "story_terms_text": signals["terms_text"], "story_events": signals["events"],
                    "story_election_years": signals["election_years"],
                    "story_signal_version": signals["signal_version"],
                })
        update_cols = [column for column in rows[0].keys() if column != "id"]
        for i in range(0, len(rows), chunk):
            stmt = pg_insert(Article).values(rows[i:i + chunk])
            set_ = {column: stmt.excluded[column] for column in update_cols}
            set_["updated_at"] = func.now()
            db.execute(stmt.on_conflict_do_update(index_elements=[Article.id], set_=set_))
        # Maintain normalized forward/reverse editorial links in the same schema.
        if db.execute(text("SELECT to_regclass('article_links')")).scalar():
            source_ids = [str(row["id"]) for row in rows]
            db.execute(text("DELETE FROM article_links WHERE source_article_id = ANY(:ids)"), {"ids": source_ids})
            links = [
                {"source": str(row["id"]), "target": str(target)}
                for row in rows for target in parse_ids(row.get("linked_ids"))
                if str(target) and str(target) != str(row["id"])
            ]
            if links:
                db.execute(text("""
                    INSERT INTO article_links (source_article_id, target_article_id)
                    VALUES (:source, :target) ON CONFLICT DO NOTHING
                """), links)
        if commit:
            db.commit()

    @staticmethod
    def retrieve_live_story_candidates(
        db: Session, *, embedding=None, story_terms=None, story_identifiers=None,
        source_id: Optional[str] = None, section: Optional[str] = None,
        branch_limit: int = 50, final_limit: int = 80, mark_stage=None,
        focus_lexical: bool = False, year: Optional[int] = None,
        as_of: Optional[datetime] = None, include_links: bool = True,
        diagnostics: Optional[dict] = None,
    ) -> List[Dict[str, Any]]:
        """Independent bounded HNSW, lexical, identifier and editorial-link branches."""
        from src.story_signals import lexical_tsquery, focused_story_query, relaxed_story_tsquery

        vec = None
        if embedding is not None:
            raw = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
            vec = "[" + ",".join(str(float(x)) for x in raw) + "]"
        if focus_lexical:
            lex_q, rank_arms = focused_story_query(story_terms or [], include_phrase_words=True)
            relaxed_q = relaxed_story_tsquery(story_terms or [], limit=6)
        else:
            lex_q, rank_arms = lexical_tsquery(story_terms or []), []
            relaxed_q = ""
        identifiers = [str(x) for x in (story_identifiers or []) if str(x)]
        merged: Dict[str, Dict[str, Any]] = {}
        bm25_scores = None
        self_bm25 = None
        relaxed_fallback_used = False

        def add(rows, branch, score_key):
            for rank, row in enumerate(rows, start=1):
                aid = str(row.id)
                item = merged.setdefault(aid, {"id": aid, "branches": [], "rrf_score": 0.0,
                                               "dense_score": 0.0, "lexical_score": 0.0,
                                               "identifier_score": 0.0, "linked": False,
                                               "vector_strategy": "none"})
                item["branches"].append(branch)
                weight = config.LIVE_V2_RRF_WEIGHTS.get(branch, 1.0)
                item["rrf_score"] += weight / (config.RRF_K + rank)
                item[score_key] = max(float(getattr(row, "score", 0.0) or 0.0), item[score_key])
                strategy = getattr(row, "vector_strategy", None)
                if strategy:
                    item["vector_strategy"] = str(strategy)
                if branch == "editorial_link":
                    item["linked"] = True

        year_filter = "AND date >= :year_start AND date < :year_end" if year else ""
        params = {"exclude": source_id, "section": section, "limit": branch_limit}
        year_filter += " AND (date IS NULL OR date <= :as_of)"
        params["as_of"] = as_of or datetime.now(timezone.utc)
        common = f"{_LIVE_FILTERS} {year_filter}"
        if year:
            params["year_start"], params["year_end"] = publication_year_bounds(year, LIVE_PUBLICATION_ZONE)
        if mark_stage:
            mark_stage("retrieval_setup")
        if vec:
            ef_search = config.LIVE_V2_EF_SEARCH
            db.execute(text(f"SET LOCAL hnsw.ef_search = {max(40, min(400, ef_search))}"))
            # Ordinary "now" requests shouldn't count 12k rows to choose an index.
            has_vector_filter = bool(section or year or as_of is not None)
            if has_vector_filter:
                threshold = int(config.LIVE_EXACT_KNN_MAX_ROWS)
                pool_probe = int(db.execute(text(f"""
                    SELECT COUNT(*) FROM (
                        SELECT 1 FROM articles WHERE TRUE {common}
                        LIMIT :probe_limit
                    ) eligible_probe
                """), {**params, "probe_limit": threshold + 1}).scalar() or 0)
                if pool_probe <= threshold:
                    db.execute(text("SET LOCAL hnsw.iterative_scan = 'off'"))
                    vector_sql = f"""
                        WITH exact_pool AS MATERIALIZED (
                            SELECT id, embedding FROM articles
                            WHERE embedding IS NOT NULL {common}
                        )
                        SELECT id, 1.0 - (embedding <=> CAST(:v AS vector)) AS score,
                               'exact'::text AS vector_strategy
                        FROM exact_pool
                        ORDER BY embedding <=> CAST(:v AS vector), id LIMIT :limit
                    """
                else:
                    db.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))
                    db.execute(text(
                        f"SET LOCAL hnsw.max_scan_tuples = "
                        f"{max(1000, min(20000, int(config.LIVE_HNSW_MAX_SCAN_TUPLES)))}"
                    ))
                    vector_sql = f"""
                        WITH ann_scan AS MATERIALIZED (
                            SELECT id, embedding <=> CAST(:v AS vector) AS distance
                            FROM articles WHERE embedding IS NOT NULL {common}
                            ORDER BY distance LIMIT :limit
                        )
                        SELECT id, 1.0 - distance AS score,
                               'hnsw'::text AS vector_strategy
                        FROM ann_scan ORDER BY distance + 0, id
                    """
                vector_params = {**params, "v": vec}
            else:
                db.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
                vector_sql = f"""
                    SELECT id, 1.0 - (embedding <=> CAST(:v AS vector)) AS score,
                           'hnsw'::text AS vector_strategy
                    FROM articles WHERE embedding IS NOT NULL {common}
                    ORDER BY embedding <=> CAST(:v AS vector) LIMIT :limit
                """
                vector_params = {**params, "v": vec}
            rows = db.execute(text(vector_sql), vector_params).fetchall()
            add(rows, "dense", "dense_score")
            if mark_stage:
                mark_stage("dense")
        lexical_rows = []
        identifier_rows = []
        link_rows = []
        if lex_q:
            search_columns = _story_search_columns(db)
            sql, lex_params = live_lexical_query(
                db, lex_q, year_filter=year_filter, rank_arms=rank_arms,
                use_weighted=focus_lexical, search_columns=search_columns,
            )
            rows = list(db.execute(text(sql), {**params, **lex_params}).fetchall())
            if focus_lexical and len(rows) < min(10, branch_limit) and relaxed_q and relaxed_q != lex_q:
                rel_sql, rel_params = live_lexical_query(
                    db, relaxed_q, year_filter=year_filter, use_weighted=focus_lexical,
                    search_columns=search_columns,
                )
                rel_rows = db.execute(text(rel_sql), {**params, **rel_params, "limit": branch_limit}).fetchall()
                seen_ids = {str(r.id) for r in rows}
                from types import SimpleNamespace
                for rr in rel_rows:
                    if str(rr.id) not in seen_ids:
                        rows.append(SimpleNamespace(id=rr.id, score=float(rr.score or 0.0) * 0.6))
                        seen_ids.add(str(rr.id))
                        relaxed_fallback_used = True
                        if len(rows) >= branch_limit:
                            break
            lexical_rows = rows
            if mark_stage:
                mark_stage("lexical")
        if identifiers:
            rows = db.execute(text(f"""
                SELECT id, cardinality(ARRAY(SELECT unnest(story_identifiers)
                       INTERSECT SELECT unnest(CAST(:ids AS text[]))))::float AS score
                FROM articles WHERE story_identifiers && CAST(:ids AS text[]) {common}
                ORDER BY score DESC, date DESC NULLS LAST, id ASC LIMIT :limit
            """), {**params, "ids": identifiers}).fetchall()
            identifier_rows = rows
            if mark_stage:
                mark_stage("identifiers")
        if include_links and source_id and db.execute(text("SELECT to_regclass('article_links')")).scalar():
            rows = db.execute(text(f"""
                SELECT a.id,
                       1.0::float AS score
                FROM article_links l
                JOIN articles a ON a.id = CASE WHEN l.source_article_id=:source
                                                THEN l.target_article_id ELSE l.source_article_id END
                WHERE (l.source_article_id=:source OR l.target_article_id=:source)
                  AND a.id <> :source AND (:section IS NULL OR a.section=:section) {year_filter}
                ORDER BY a.id ASC LIMIT :limit
            """), {**params, "source": source_id}).fetchall()
            link_rows = rows

        if source_id and mark_stage:
            mark_stage("editorial_links")

        # BM25 is a scorer, never a second keyword vote in reciprocal rank fusion.
        bm25_status = "disabled" if not config.BUILD_LIVE_BM25 else "no_query"
        if config.BUILD_LIVE_BM25 and lex_q:
            from db.live_bm25 import score_live_pool
            pool = set(merged)
            for branch in (lexical_rows, identifier_rows, link_rows):
                pool.update(str(r.id) for r in branch)
            if source_id:
                pool.add(source_id)
            terms = " ".join(str(t) for t in (story_terms or [])) or lex_q
            bm25_scores, bm25_status = score_live_pool(db, pool, terms)
            if bm25_scores is not None:
                self_bm25 = bm25_scores.get(source_id)
                lexical_rows.sort(key=lambda r: -bm25_scores[str(r.id)])
            if mark_stage:
                mark_stage("bm25")
        if diagnostics is not None:
            diagnostics["bm25_status"] = bm25_status
            diagnostics["lexical_method"] = ("candidate_bm25" if bm25_scores is not None
                                              else "ts_rank_cd" if lex_q else "none")
        add(lexical_rows, "distinctive_lexical", "lexical_score")
        add(identifier_rows, "story_identifier", "identifier_score")
        add(link_rows, "editorial_link", "identifier_score")

        # High-precision branches and a bounded lexical reserve cannot be crowded out by dense neighbours.
        priority_items = [
            x for x in merged.values() if (x["linked"] or x["identifier_score"] > 0)
        ]
        priority_items.sort(key=lambda x: (-x["rrf_score"], x["id"]))
        priority_ids = {x["id"] for x in priority_items}

        lex_reserve_cap = min(15, max(5, final_limit // 5))
        lex_items = [
            x for x in merged.values()
            if "distinctive_lexical" in x["branches"] and x["id"] not in priority_ids
        ]
        lex_items.sort(key=lambda x: (-x["rrf_score"], x["id"]))
        lex_reserve = lex_items[:lex_reserve_cap]
        reserved_ids = priority_ids | {x["id"] for x in lex_reserve}

        rest = [x for x in merged.values() if x["id"] not in reserved_ids]
        rest.sort(key=lambda x: (-x["rrf_score"], x["id"]))
        ordered = (priority_items + lex_reserve + rest)[:final_limit]
        if not ordered:
            return []
        ids = [x["id"] for x in ordered]
        # Score PostgreSQL lexical overlap for dense-only candidates too, without
        # granting them a retrieval-branch vote.
        lexical_ids = [x["id"] for x in ordered if "distinctive_lexical" in x["branches"]]
        eval_q = (relaxed_q or lex_q) if focus_lexical else lex_q
        eval_mult = 0.6 if (focus_lexical and relaxed_q and relaxed_q != lex_q) else 1.0
        doc_sql = "to_tsvector('simple', coalesce(story_terms_text, ''))"
        query_sql = "to_tsquery('simple', :lex_q)"
        lexical_projection = (f"CASE WHEN id <> ALL(:lexical_ids) AND {doc_sql} @@ {query_sql} "
                              f"THEN ts_rank_cd({doc_sql}, {query_sql}) * :eval_mult ELSE 0 END"
                              if eval_q and focus_lexical else "0")
        rows = db.execute(text(f"""
            SELECT id,title,description,section,subsection,date,url,image,page_views,unique_users,
                   linked_ids,is_live,vector_send(embedding) AS embedding,story_identifiers,story_terms,story_election_years,story_events,
                   {lexical_projection} AS exact_lexical
            FROM articles WHERE id = ANY(:ids)
        """), {"ids": ids, "lex_q": eval_q, "lexical_ids": lexical_ids, "eval_mult": eval_mult}).fetchall()
        article_map = {str(r.id): r for r in rows}
        source_vector = None if embedding is None else np.asarray(embedding, dtype=np.float32)
        source_norm = np.linalg.norm(source_vector) if source_vector is not None else 0
        results = []
        for item in ordered:
            r = article_map.get(item["id"])
            if not r:
                continue
            item["lexical_method"] = ("candidate_bm25" if bm25_scores is not None
                                      else "ts_rank_cd" if lex_q else "none")
            item["focused_query_run"] = bool(lex_q and focus_lexical)
            item["relaxed_fallback_used"] = relaxed_fallback_used
            item["self_bm25"] = self_bm25
            item["bm25_raw"] = bm25_scores[item["id"]] if bm25_scores is not None else None
            item["lexical_score"] = max(item["lexical_score"], float(r.exact_lexical))
            item.update({
                "title": r.title or "", "description": r.description or "",
                "section": r.section or "", "subsection": r.subsection or "",
                "date": r.date, "url": r.url or "", "image": r.image or "",
                "page_views": int(r.page_views or 0), "unique_users": int(r.unique_users or 0),
                "linked_ids": r.linked_ids, "is_live": bool(r.is_live),
                # pgvector binary format: two int16 header fields, then network-order float32s.
                "embedding": (np.frombuffer(r.embedding, dtype=">f4", offset=4).astype(np.float32)
                              if r.embedding is not None else None),
                "story_identifiers": r.story_identifiers or [], "story_terms_list": r.story_terms or [],
                "story_election_years": r.story_election_years or [],
                "story_events": r.story_events or [],
            })
            # Keyword/identifier/link candidates also have stored vectors. A zero
            # score here used to incorrectly reject everything outside HNSW's top k.
            # This bounded exact comparison does not add a retrieval-branch vote.
            if source_vector is not None and item["embedding"] is not None:
                b = item["embedding"]
                denominator = float(source_norm * np.linalg.norm(b))
                if source_vector.shape == b.shape and denominator > 0:
                    item["dense_score"] = float(np.clip(np.dot(source_vector, b) / denominator, -1.0, 1.0))
            results.append(item)
        return results

    @staticmethod
    def bulk_set_embeddings(db: Session, ids: List[str], vectors, chunk: int = 500):
        for i in range(0, len(ids), chunk):
            db.bulk_update_mappings(Article, [
                {"id": article_id, "embedding": vector.tolist()}
                for article_id, vector in zip(ids[i:i + chunk], vectors[i:i + chunk])
            ])
        db.commit()

    @staticmethod
    def backfill_story_metadata(
        db: Session,
        batch_size: int = 500,
        target_version: Optional[str] = None,
        force: bool = False,
    ) -> int:
        """Versioned, resumable live metadata backfill; embeddings and HNSW are untouched."""
        from src.story_signals import STORY_SIGNAL_VERSION, extract_story_signals
        from db.live_bm25 import load_idf_lookup

        version = target_version or STORY_SIGNAL_VERSION
        query = db.query(Article)
        if not force:
            query = query.filter(
                Article.story_terms_text.is_(None)
                | Article.story_signal_version.is_(None)
                | (Article.story_signal_version != version)
            )
        rows = query.order_by(Article.id).limit(batch_size).with_for_update(skip_locked=True).all()
        if not rows:
            return 0
        idf_lookup, corpus_n = load_idf_lookup(db)
        payload = []
        for article in rows:
            signals = extract_story_signals(
                article.title,
                article.description or "",
                article.body or "",
                idf_lookup=idf_lookup,
                corpus_n=corpus_n,
            )
            payload.append({
                "id": article.id, "story_identifiers": signals["identifiers"],
                "story_terms": signals["terms"], "story_terms_text": signals["terms_text"],
                "story_events": signals["events"], "story_election_years": signals["election_years"],
                "story_signal_version": version,
            })
        db.bulk_update_mappings(Article, payload)
        db.commit()
        # Reuse upsert link maintenance without rewriting article content.
        if db.execute(text("SELECT to_regclass('article_links')")).scalar():
            for article in rows:
                db.execute(text("DELETE FROM article_links WHERE source_article_id=:source"), {"source": article.id})
                links = [{"source": article.id, "target": target} for target in parse_ids(article.linked_ids)]
                if links:
                    db.execute(text("INSERT INTO article_links(source_article_id,target_article_id) VALUES (:source,:target) ON CONFLICT DO NOTHING"), links)
            db.commit()
        return len(rows)

    # ──────────────────────────────────────────────────────────────────────────
    # Precomputed Recommendations
    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def save_recommendations(
        db: Session,
        article_id: str,
        recommendations: List[Dict[str, Any]],
        commit: bool = True,
    ):
        """
        Atomically saves precomputed recommendations for an article.
        recommendations: list of dicts with keys:
            'recommended_article_id', 'rank', 'score', 'rerank_score', 'method', 'reason'
        'rerank_score' is the raw cross-encoder probability for this (source -> recommended)
        pair, computed with the source article as the query. It is used by the incremental
        reverse-push to compare a new article against an existing article's stored entries.
        """
        db.query(ArticleRecommendation).filter(
            ArticleRecommendation.article_id == article_id
        ).delete(synchronize_session=False)
        db.flush()

        rows = []
        for item in recommendations:
            rec = dict(
                article_id=article_id,
                recommended_article_id=item["recommended_article_id"],
                rank=item["rank"],
                rank_raw=item.get("rank_raw"),
                score=item.get("score", 0.0),
                boosted_score=item.get("boosted_score"),
                rerank_score=item.get("rerank_score"),
                pipeline_version=item.get("pipeline_version"),
                method=item.get("method", "neural_hybrid_rerank"),
                reason=item.get("reason", "High topic and semantic relevance"),
            )
            rows.append(rec)
        if rows:
            db.execute(ArticleRecommendation.__table__.insert(), rows)
        if commit:
            db.commit()

    @staticmethod
    def invalidate_candidate_pairs(db: Session, article_ids: List[str]) -> None:
        """An edited article invalidates neural scores in both pair directions."""
        if not article_ids:
            return
        params = {"ids": list(article_ids)}
        db.execute(text("""
            DELETE FROM recommendation_candidate_cache
            WHERE article_id = ANY(:ids) OR candidate_article_id = ANY(:ids)
        """), params)
        db.execute(text("""
            UPDATE article_recommendations SET rerank_score = NULL
            WHERE article_id = ANY(:ids) OR recommended_article_id = ANY(:ids)
        """), params)

    @staticmethod
    def replace_candidate_cache(
        db: Session, article_id: str, candidates: List[Dict[str, Any]]
    ) -> None:
        """Replace one source article's bounded reranked candidate shortlist.

        The active schema is selected by the caller.  This cache is an internal
        maintenance structure and never changes the reader-facing top-10 API.
        """
        db.execute(text("DELETE FROM recommendation_candidate_cache WHERE article_id = :article_id"),
                   {"article_id": article_id})
        if not candidates:
            return
        db.execute(text("""
            INSERT INTO recommendation_candidate_cache (
                article_id, candidate_article_id, bm25_score, dense_score,
                rerank_score, bm25_rank, dense_rank, self_bm25, pipeline_version, pair_revision
            ) VALUES (
                :article_id, :candidate_article_id, :bm25_score, :dense_score,
                :rerank_score, :bm25_rank, :dense_rank, :self_bm25, :pipeline_version, :pair_revision
            )
        """), [dict(pair_revision=None) | row for row in candidates])

    @staticmethod
    def candidate_cache_batch(db, ids):
        result = {}
        rows = db.execute(text("""
            SELECT * FROM recommendation_candidate_cache WHERE article_id = ANY(:ids)
            ORDER BY article_id, dense_rank NULLS LAST, bm25_rank NULLS LAST, candidate_article_id
        """), {"ids": ids}).mappings()
        for row in rows:
            result.setdefault(row["article_id"], []).append(row)
        return result

    @staticmethod
    def get_candidate_cache(db: Session, article_id: str) -> List[Dict[str, Any]]:
        rows = db.execute(text("""
            SELECT candidate_article_id, bm25_score, dense_score, rerank_score,
                   bm25_rank, dense_rank, self_bm25, pipeline_version
            FROM recommendation_candidate_cache
            WHERE article_id = :article_id
            ORDER BY dense_rank NULLS LAST, bm25_rank NULLS LAST, candidate_article_id
        """), {"article_id": article_id}).mappings().all()
        return [dict(row) for row in rows]

    @staticmethod
    def get_precomputed_rows(
        db: Session,
        article_id: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Lightweight read of an article's own stored recommendations (no join).

        Returns dicts with the ids, scores AND the raw rerank_score, which the
        incremental reverse-push needs in order to merge new candidates into an
        existing article's list.
        """
        rows = db.query(ArticleRecommendation).filter(
            ArticleRecommendation.article_id == article_id
        ).order_by(ArticleRecommendation.rank).limit(limit).all()
        return [{
            "recommended_article_id": r.recommended_article_id,
            "rank": r.rank,
            "rank_raw": r.rank_raw,
            "score": r.score,
            "boosted_score": r.boosted_score,
            "rerank_score": r.rerank_score,
            "pipeline_version": r.pipeline_version,
            "method": r.method,
            "reason": r.reason,
        } for r in rows]

    @staticmethod
    def get_precomputed_recommendations(
        db: Session,
        article_id: str,
        limit: int = 10,
        diversify: bool = True,
        model_version: str = "384d",
        pipeline_version: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fast lookup: Retrieves precomputed top recommendations for an article
        in sub-5ms by joining with the articles table.
        If diversify=True, orders by MMR-diversified rank.
        If diversify=False, orders by pure relevance (rank_raw / score) without MMR penalty.
        """
        from sqlalchemy import func
        order_col = ArticleRecommendation.rank if diversify else func.coalesce(ArticleRecommendation.rank_raw, ArticleRecommendation.rank)
        query = db.query(ArticleRecommendation, Article).join(
            Article, ArticleRecommendation.recommended_article_id == Article.id
        ).filter(
            ArticleRecommendation.article_id == article_id
        )
        if pipeline_version is not None:
            query = query.filter(ArticleRecommendation.pipeline_version == pipeline_version)
        recs = query.order_by(
            order_col
        ).limit(limit).all()

        results = []
        for rec, art in recs:
            art_dict = art.to_dict()
            art_dict["rank"] = rec.rank
            art_dict["rank_raw"] = rec.rank_raw or rec.rank
            art_dict["score"] = rec.score
            art_dict["boosted_score"] = rec.boosted_score
            art_dict["rerank_score"] = rec.rerank_score
            art_dict["method"] = rec.method
            art_dict["reason"] = rec.reason or "High topic and semantic relevance"
            art_dict["pipeline_version"] = rec.pipeline_version
            results.append(art_dict)
        return results

    @staticmethod
    def count_total_recommendations(db: Session, model_version: str = "384d") -> int:
        return db.query(func.count(ArticleRecommendation.id)).scalar() or 0

    @staticmethod
    def clear_all_data(db: Session) -> Dict[str, int]:
        """
        Clears all articles, precomputed recommendations, and ingestion jobs from PostgreSQL.
        """
        # The maintenance cache has no foreign keys by design, so it can stay
        # compact and be created independently in older dataset schemas.
        cache_exists = db.execute(text("SELECT to_regclass('recommendation_candidate_cache')")).scalar()
        if cache_exists:
            db.execute(text("DELETE FROM recommendation_candidate_cache"))
        n_recs = db.query(ArticleRecommendation).delete()
        n_articles = db.query(Article).delete()
        n_jobs = db.query(IngestionJob).delete()
        db.commit()
        return {
            "articles_deleted": n_articles,
            "recommendations_deleted": n_recs,
            "jobs_deleted": n_jobs
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Ingestion Jobs (Editor Side Tracking)
    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def create_job(
        db: Session,
        job_id: str,
        filename: str,
        total_articles: int = 0,
        pipeline_version: Optional[str] = None,
        pipeline_type: Optional[str] = None,
        reverse_strategy: Optional[str] = None,
    ) -> IngestionJob:
        job = IngestionJob(
            id=job_id,
            filename=filename,
            pipeline_version=pipeline_version,
            pipeline_type=pipeline_type,
            reverse_strategy=reverse_strategy,
            total_articles=total_articles,
            processed_articles=0,
            status="pending",
            message="Job created, awaiting worker..."
        )
        db.add(job)
        db.commit()
        try:
            db.refresh(job)
        except Exception:
            pass
        return job

    @staticmethod
    def update_job(
        db: Session,
        job_id: str,
        status: Optional[str] = None,
        total_articles: Optional[int] = None,
        processed_articles: Optional[int] = None,
        refreshed_articles: Optional[int] = None,
        pipeline_version: Optional[str] = None,
        pipeline_type: Optional[str] = None,
        message: Optional[str] = None,
        error: Optional[str] = None
    ) -> Optional[IngestionJob]:
        job = db.query(IngestionJob).filter(IngestionJob.id == job_id).first()
        if not job:
            return None

        # Keep the row self-consistent even if an early STAGE update was lost
        # or the worker never got to write it: a STAGE message means work has
        # begun, and "Embedded N / M" carries the true total.
        if message:
            msg = str(message)
            if job.status == "pending" and msg.startswith("STAGE:"):
                job.status = "processing"
            if not job.total_articles:
                m = re.search(r"Embedded\s+(\d+)\s*/\s*(\d+)", msg, re.I)
                if m and int(m.group(2)) > 0:
                    job.total_articles = int(m.group(2))

        changes = {
            "status": status,
            "total_articles": total_articles,
            "processed_articles": processed_articles,
            "refreshed_articles": refreshed_articles,
            "pipeline_version": pipeline_version,
            "pipeline_type": pipeline_type,
            "message": message,
            "error": error,
        }
        for field, value in changes.items():
            if value is not None:
                setattr(job, field, value)
        # PostgreSQL now() is the transaction start, which can predate a
        # long embedding or rerank pass. Timestamp the actual progress write.
        job.updated_at = func.clock_timestamp()
        counters = job.processed_articles, job.total_articles, job.message
        db.commit()
        from src import compute_control
        compute_control.progress(job_id, *counters)
        try:
            db.refresh(job)
        except Exception:
            pass
        return job


    @staticmethod
    def get_job(db: Session, job_id: str) -> Optional[IngestionJob]:
        return db.query(IngestionJob).filter(IngestionJob.id == job_id).first()

    @staticmethod
    def list_recent_jobs(db: Session, limit: int = 10, pipeline_type: Optional[str] = None) -> List[IngestionJob]:
        query = db.query(IngestionJob)
        if pipeline_type:
            query = query.filter(IngestionJob.pipeline_type == pipeline_type)
        return query.order_by(desc(IngestionJob.created_at)).limit(limit).all()

    @staticmethod
    def get_ingestion_summary(db: Session) -> Dict[str, Any]:
        """Aggregate upload history: job counts and articles/recommendations ingested."""
        done = IngestionJob.status == "completed"
        row = db.query(
            func.count(IngestionJob.id),
            func.count(IngestionJob.id).filter(done),
            func.count(IngestionJob.id).filter(IngestionJob.status == "failed"),
            func.coalesce(func.sum(IngestionJob.total_articles).filter(done), 0),
            func.coalesce(func.sum(IngestionJob.refreshed_articles).filter(done), 0),
        ).one()
        keys = ("total_jobs", "completed_jobs", "failed_jobs",
                "articles_ingested", "refreshed_articles")
        return {key: int(value or 0) for key, value in zip(keys, row)}

    @staticmethod
    def get_active_job(db: Session) -> Optional[IngestionJob]:
        return (
            db.query(IngestionJob)
            .filter(IngestionJob.status.in_(["processing", "pending"]))
            .order_by(desc(IngestionJob.created_at))
            .first()
        )

    @staticmethod
    def fail_orphaned_jobs(db: Session) -> int:
        """Mark jobs left in pending/processing after a server restart as failed across all schemas."""
        total_failed = 0
        # Kaggle workers survive a web restart. Their queue reconciles failed runs.
        jobs = (
            db.query(IngestionJob)
            .filter(IngestionJob.status.in_(["processing", "pending"]), ~IngestionJob.id.startswith("kg-"))
            .all()
        )
        for job in jobs:
            job.status = "failed"
            job.error = "Interrupted because the API server restarted."
            job.message = "Processing encountered an error"
        db.commit()
        total_failed += len(jobs)

        # 2. Clean all isolated dataset schemas
        try:
            schemas = db.execute(text("SELECT schema_name FROM public.datasets WHERE schema_name != 'public'")).fetchall()
            for (sch,) in schemas:
                if not sch:
                    continue
                safe_sch = re.sub(r"[^a-zA-Z0-9_]", "", str(sch))
                res = db.execute(text(
                    f"UPDATE {safe_sch}.ingestion_jobs SET status = 'failed', "
                    f"error = 'Interrupted because the API server restarted.', "
                    f"message = 'Processing encountered an error' "
                    f"WHERE status IN ('processing', 'pending') AND id NOT LIKE 'kg-%'"
                ))
                db.commit()
                total_failed += (res.rowcount or 0)
        except Exception:
            pass

        return total_failed

    @staticmethod
    def retrieve_hybrid_candidates(
        db: Session,
        embedding: Optional[Union[List[float], np.ndarray, str]] = None,
        query_text: Optional[str] = None,
        limit: int = 20,
        n_retrieve: int = 50,
        section: Optional[str] = None,
        subsection: Optional[str] = None,
        min_date: Optional[datetime] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        exclude_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Bounded candidate retrieval directly in PostgreSQL.
        Uses HNSW index on 384-D embeddings + GIN full-text index on weighted
        headline/description expressions + story-term quorum fallback when strict
        matching is sparse. Returns embeddings & story signals on the bounded shortlist
        to avoid follow-up N+1 hydration queries.
        """
        from itertools import combinations
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        vec_str = None
        query_vec = None
        if embedding is not None:
            if isinstance(embedding, str):
                vec_str = embedding
                try:
                    query_vec = np.fromstring(embedding.strip("[]"), sep=",", dtype=np.float32)
                except Exception:
                    query_vec = None
            elif hasattr(embedding, "tolist"):
                raw_list = [float(x) for x in embedding.tolist()]
                vec_str = "[" + ",".join(str(x) for x in raw_list) + "]"
                query_vec = np.asarray(raw_list, dtype=np.float32)
            elif isinstance(embedding, (list, tuple)):
                raw_list = [float(x) for x in embedding]
                vec_str = "[" + ",".join(str(x) for x in raw_list) + "]"
                query_vec = np.asarray(raw_list, dtype=np.float32)

        q_clean = (query_text or "").strip()
        if not vec_str and not q_clean:
            return []

        date_from = date_from or min_date
        params = {
            "exclude_id": exclude_id,
            "section": section,
            "subsection": subsection,
            "date_from": date_from,
            "date_to": date_to,
            "limit": limit,
            "n_retrieve": n_retrieve,
        }
        filters = """
          AND (:exclude_id IS NULL OR a.id != :exclude_id)
          AND (:section IS NULL OR a.section = :section)
          AND (:subsection IS NULL OR a.subsection = :subsection)
          AND (:date_from IS NULL OR a.date >= :date_from)
          AND (:date_to IS NULL OR a.date < :date_to)
        """

        has_vector_filter = any((section, subsection, date_from, date_to))
        exact_threshold = int(config.LIVE_EXACT_KNN_MAX_ROWS)
        vector_pool_probe = None
        use_exact_vector = False
        if vec_str and has_vector_filter and not (subsection and not section):
            probe_sql = f"""
                SELECT COUNT(*) FROM (
                    SELECT 1 FROM articles a
                    WHERE TRUE {filters}
                    LIMIT :probe_limit
                ) eligible_probe
            """
            vector_pool_probe = int(db.execute(
                text(probe_sql), {**params, "probe_limit": exact_threshold + 1}
            ).scalar() or 0)
            use_exact_vector = vector_pool_probe <= exact_threshold

        if vec_str:
            ef_search = max(int(config.LIVE_HNSW_EF_SEARCH), n_retrieve * 4)
            db.execute(text(f"SET LOCAL hnsw.ef_search = {max(40, min(400, ef_search))}"))
            if has_vector_filter and not use_exact_vector:
                db.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))
                db.execute(text(
                    f"SET LOCAL hnsw.max_scan_tuples = "
                    f"{max(1000, min(20000, int(config.LIVE_HNSW_MAX_SCAN_TUPLES)))}"
                ))
            else:
                db.execute(text("SET LOCAL hnsw.iterative_scan = 'off'"))

        def dense_ctes(limit_parameter: str) -> str:
            if use_exact_vector:
                return f"""
                exact_pool AS MATERIALIZED (
                    SELECT a.id, a.embedding
                    FROM articles a
                    WHERE a.embedding IS NOT NULL {filters}
                ),
                dense_matches AS (
                    SELECT id,
                           1.0 - (embedding <=> CAST(:v AS vector)) AS dense_score,
                           ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:v AS vector)) AS dense_rank,
                           'exact'::text AS vector_strategy
                    FROM exact_pool
                    ORDER BY embedding <=> CAST(:v AS vector)
                    LIMIT :{limit_parameter}
                )
                """
            return f"""
                ann_scan AS MATERIALIZED (
                    SELECT a.id, a.embedding <=> CAST(:v AS vector) AS distance
                    FROM articles a
                    WHERE a.embedding IS NOT NULL {filters}
                    ORDER BY distance
                    LIMIT :{limit_parameter}
                ),
                dense_matches AS (
                    SELECT id, 1.0 - distance AS dense_score,
                           ROW_NUMBER() OVER (ORDER BY distance + 0) AS dense_rank,
                           'hnsw'::text AS vector_strategy
                    FROM ann_scan
                )
            """

        doc_expr = "to_tsvector('english', coalesce(a.title, '') || ' ' || coalesce(a.description, ''))"
        weighted_expr = (
            "setweight(to_tsvector('english', coalesce(a.title, '')), 'A') || "
            "setweight(to_tsvector('english', coalesce(a.description, '')), 'B')"
        )
        tsq_expr = "websearch_to_tsquery('english', :q)"
        phrase_expr = "phraseto_tsquery('english', :q)"

        if vec_str and not q_clean:
            sql = f"""
                WITH {dense_ctes('limit')}
                SELECT a.id, a.title, a.description, a.section, a.subsection, a.date, a.url, a.image,
                       a.page_views, a.unique_users, a.text_rerank, a.linked_ids,
                       d.dense_score,
                       0.0 AS bm25_score,
                       (1.0 / (60.0 + d.dense_rank)) AS rrf_score,
                       d.vector_strategy,
                       vector_send(a.embedding) AS embedding_bin,
                       a.story_identifiers, a.story_terms, a.story_election_years
                FROM dense_matches d
                JOIN articles a ON a.id = d.id
                ORDER BY d.dense_rank
                LIMIT :limit;
            """
            rows = db.execute(text(sql), {**params, "v": vec_str}).fetchall()
        elif q_clean and not vec_str:
            sql = f"""
                WITH tsq AS (
                    SELECT {tsq_expr} AS wq, {phrase_expr} AS pq
                ),
                lex_raw AS MATERIALIZED (
                    SELECT a.id,
                           ts_rank_cd({doc_expr}, tsq.wq) AS raw_bm25,
                           a.date
                    FROM articles a, tsq
                    WHERE {doc_expr} @@ tsq.wq
                      {filters}
                    ORDER BY raw_bm25 DESC, a.date DESC NULLS LAST
                    LIMIT :limit
                ),
                lex_scored AS (
                    SELECT a.id, a.title, a.description, a.section, a.subsection, a.date, a.url, a.image,
                           a.page_views, a.unique_users, a.text_rerank, a.linked_ids,
                           0.0 AS dense_score,
                           (
                             GREATEST(l.raw_bm25, ts_rank_cd({weighted_expr}, tsq.wq))
                             + CASE WHEN to_tsvector('english', coalesce(a.title, '')) @@ tsq.pq THEN 0.35 ELSE 0.0 END
                           ) AS bm25_score,
                           'none'::text AS vector_strategy,
                           vector_send(a.embedding) AS embedding_bin,
                           a.story_identifiers, a.story_terms, a.story_election_years
                    FROM lex_raw l
                    JOIN articles a ON a.id = l.id
                    CROSS JOIN tsq
                )
                SELECT id, title, description, section, subsection, date, url, image,
                       page_views, unique_users, text_rerank, linked_ids,
                       dense_score, bm25_score,
                       (1.0 / (60.0 + ROW_NUMBER() OVER (ORDER BY bm25_score DESC, date DESC NULLS LAST))) AS rrf_score,
                       vector_strategy, embedding_bin,
                       story_identifiers, story_terms, story_election_years
                FROM lex_scored
                ORDER BY bm25_score DESC, date DESC NULLS LAST
                LIMIT :limit;
            """
            rows = db.execute(text(sql), {**params, "q": q_clean}).fetchall()
        else:
            sql = f"""
            WITH tsq AS (
                SELECT {tsq_expr} AS wq, {phrase_expr} AS pq
            ),
            {dense_ctes('n_retrieve')},
            lex_raw AS MATERIALIZED (
                SELECT a.id,
                       ts_rank_cd({doc_expr}, tsq.wq) AS raw_bm25,
                       a.date
                FROM articles a, tsq
                WHERE {doc_expr} @@ tsq.wq
                  {filters}
                ORDER BY raw_bm25 DESC, a.date DESC NULLS LAST
                LIMIT :n_retrieve
            ),
            lexical_matches AS (
                SELECT id, raw_bm25,
                       ROW_NUMBER() OVER (ORDER BY raw_bm25 DESC, date DESC NULLS LAST) AS bm25_rank
                FROM lex_raw
            ),
            combined AS (
                SELECT COALESCE(d.id, l.id) AS id,
                       COALESCE(d.dense_score, 0.0) AS dense_score,
                       COALESCE(l.raw_bm25, 0.0) AS raw_bm25,
                       (COALESCE(1.0 / (60.0 + d.dense_rank), 0.0) + COALESCE(1.0 / (60.0 + l.bm25_rank), 0.0)) AS rrf_score,
                       COALESCE(d.vector_strategy, 'none') AS vector_strategy
                FROM dense_matches d
                FULL OUTER JOIN lexical_matches l ON d.id = l.id
            )
            SELECT a.id, a.title, a.description, a.section, a.subsection, a.date, a.url, a.image,
                   a.page_views, a.unique_users, a.text_rerank, a.linked_ids,
                   c.dense_score,
                   (
                     CASE
                       WHEN {doc_expr} @@ tsq.wq THEN
                         GREATEST(c.raw_bm25, ts_rank_cd({weighted_expr}, tsq.wq))
                         + CASE WHEN to_tsvector('english', coalesce(a.title, '')) @@ tsq.pq THEN 0.35 ELSE 0.0 END
                       ELSE 0.0
                     END
                   ) AS bm25_score,
                   c.rrf_score,
                   c.vector_strategy,
                   vector_send(a.embedding) AS embedding_bin,
                   a.story_identifiers, a.story_terms, a.story_election_years
            FROM combined c
            JOIN articles a ON a.id = c.id
            CROSS JOIN tsq
            ORDER BY c.rrf_score DESC
            LIMIT :limit;
            """
            rows = db.execute(text(sql), {**params, "v": vec_str, "q": q_clean}).fetchall()

        # Tier-2 quorum fallback when strict websearch matching yields fewer than limit rows
        lexical_hit_count = sum(1 for r in rows if float(r[13] or 0.0) > 0.0)
        if q_clean and lexical_hit_count < limit:
            q_tokens = [
                t for t in dict.fromkeys(re.findall(r"[a-z0-9]+", q_clean.lower()))
                if len(t) >= 3 and t not in ENGLISH_STOP_WORDS
            ][:6]
            if len(q_tokens) >= 2:
                has_story_search = bool(db.execute(text(
                    "SELECT to_regclass(format('%I.article_story_search', current_schema())) IS NOT NULL"
                )).scalar())
                if has_story_search:
                    pairs = [f"({a} & {b})" for a, b in list(combinations(q_tokens, 2))[:15]]
                    quorum_q = " | ".join(pairs)
                    existing_ids = [str(r[0]) for r in rows]
                    need = max(1, limit - lexical_hit_count)
                    quorum_sql = f"""
                        WITH q_hits AS MATERIALIZED (
                            SELECT s.id,
                                   ts_rank_cd(s.document, to_tsquery('simple', :quorum_q)) * 0.45 AS q_score
                            FROM article_story_search s
                            WHERE s.document @@ to_tsquery('simple', :quorum_q)
                              AND NOT (s.id = ANY(:seen_ids))
                              AND (:exclude_id IS NULL OR s.id != :exclude_id)
                              AND (:section IS NULL OR s.section = :section)
                              AND (:date_from IS NULL OR s.date >= :date_from)
                              AND (:date_to IS NULL OR s.date < :date_to)
                            ORDER BY q_score DESC, s.date DESC NULLS LAST
                            LIMIT :need_scan
                        )
                        SELECT a.id, a.title, a.description, a.section, a.subsection, a.date, a.url, a.image,
                               a.page_views, a.unique_users, a.text_rerank, a.linked_ids,
                               0.0 AS dense_score,
                               qh.q_score AS bm25_score,
                               (1.0 / (80.0 + ROW_NUMBER() OVER (ORDER BY qh.q_score DESC))) AS rrf_score,
                               'none'::text AS vector_strategy,
                               vector_send(a.embedding) AS embedding_bin,
                               a.story_identifiers, a.story_terms, a.story_election_years
                        FROM q_hits qh
                        JOIN articles a ON a.id = qh.id
                        WHERE (:subsection IS NULL OR a.subsection = :subsection)
                        ORDER BY qh.q_score DESC, a.date DESC NULLS LAST
                        LIMIT :need;
                    """
                    extra_rows = db.execute(text(quorum_sql), {
                        **params,
                        "quorum_q": quorum_q,
                        "seen_ids": existing_ids,
                        "need_scan": need * 2 if subsection else need,
                        "need": need,
                    }).fetchall()
                    if extra_rows:
                        rows = list(rows) + list(extra_rows)

        q_norm = float(np.linalg.norm(query_vec)) if query_vec is not None else 0.0
        results = []
        for r in rows[:limit]:
            emb_bin = r[16]
            cand_vec = (
                np.frombuffer(emb_bin, dtype=">f4", offset=4).astype(np.float32)
                if emb_bin is not None else None
            )
            dense_score = float(r[12] or 0.0)
            if query_vec is not None and cand_vec is not None and q_norm > 0.0 and query_vec.shape == cand_vec.shape:
                denom = float(q_norm * np.linalg.norm(cand_vec))
                if denom > 0.0:
                    dense_score = float(np.clip(np.dot(query_vec, cand_vec) / denom, -1.0, 1.0))

            results.append({
                "id": str(r[0]),
                "title": str(r[1] or ""),
                "description": str(r[2] or ""),
                "section": str(r[3] or ""),
                "subsection": str(r[4] or ""),
                "date": r[5],
                "url": str(r[6] or ""),
                "image": str(r[7] or ""),
                "page_views": int(r[8] or 0),
                "unique_users": int(r[9] or 0),
                "text_rerank": str(r[10] or r[1] or ""),
                "linked_ids": r[11],
                "dense_score": dense_score,
                "bm25_score": float(r[13] or 0.0),
                "rrf_score": float(r[14] or 0.0),
                "vector_strategy": str(r[15] or "none"),
                "embedding": cand_vec,
                "story_identifiers": r[17] or [],
                "story_terms_list": r[18] or [],
                "story_election_years": r[19] or [],
                "vector_pool_probe": vector_pool_probe,
                "vector_pool_probe_capped": vector_pool_probe == exact_threshold + 1,
            })
        return results
