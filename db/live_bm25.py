"""Optional per-live-schema BM25 statistics. The existing GIN index nominates candidates."""
import re

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

import config


def ensure_live_bm25(db, schema):
    if not re.fullmatch(r"ds_[a-zA-Z0-9_]+", schema):
        raise ValueError("Expected an isolated dataset schema")
    exists = text("SELECT to_regclass(:name)")
    name = {"name": f"{schema}.bm25_doc"}
    if db.scalar(exists, name):
        return
    db.execute(text(f"LOCK TABLE {schema}.articles IN SHARE ROW EXCLUSIVE MODE"))
    if db.scalar(exists, name):
        return
    # Limit body text at ingestion. Preserve term frequencies for each retained lexeme.
    db.execute(text(f"""
        CREATE TABLE {schema}.bm25_doc (id varchar(100) PRIMARY KEY, tf jsonb NOT NULL, dl integer NOT NULL);
        CREATE TABLE {schema}.bm25_df (term text PRIMARY KEY, df bigint NOT NULL);
        CREATE TABLE {schema}.bm25_corpus (singleton boolean PRIMARY KEY CHECK(singleton),
                                           n bigint NOT NULL, tokens bigint NOT NULL);
        INSERT INTO {schema}.bm25_corpus VALUES (true,0,0);
        CREATE FUNCTION {schema}.bm25_terms(title text, summary text, tags text, body text)
        RETURNS jsonb LANGUAGE sql IMMUTABLE AS $$
            SELECT coalesce(jsonb_object_agg(word, freq), '{{}}'::jsonb)
            FROM (SELECT word,count(*) freq FROM regexp_split_to_table(lower(concat_ws(' ',
                title,title,title,summary,summary,tags,left(body,1200))), '[^a-z0-9]+') word
                WHERE length(word) BETWEEN 2 AND 100 GROUP BY word) counts
        $$;
        INSERT INTO {schema}.bm25_doc
        SELECT id, tf, coalesce((SELECT sum(value::int) FROM jsonb_each_text(tf)),0)
        FROM (SELECT id,{schema}.bm25_terms(title,description,story_terms_text,body) tf FROM {schema}.articles) docs;
        INSERT INTO {schema}.bm25_df SELECT term,count(*) FROM {schema}.bm25_doc,
            jsonb_object_keys(tf) term GROUP BY term;
        UPDATE {schema}.bm25_corpus SET (n,tokens)=(SELECT count(*),coalesce(sum(dl),0) FROM {schema}.bm25_doc);

        CREATE FUNCTION {schema}.bm25_sync() RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE prev jsonb; curr jsonb; old_len integer; new_len integer;
        BEGIN
            IF TG_OP='TRUNCATE' THEN
                TRUNCATE {schema}.bm25_doc,{schema}.bm25_df;
                UPDATE {schema}.bm25_corpus SET n=0,tokens=0;
                RETURN NULL;
            END IF;
            IF TG_OP='UPDATE' AND (NEW.id,NEW.title,NEW.description,NEW.story_terms_text,left(NEW.body,1200))
              IS NOT DISTINCT FROM (OLD.id,OLD.title,OLD.description,OLD.story_terms_text,left(OLD.body,1200))
              THEN RETURN NULL; END IF;
            IF TG_OP <> 'INSERT' THEN
                DELETE FROM {schema}.bm25_doc WHERE id=OLD.id RETURNING tf,dl INTO prev,old_len;
            END IF;
            IF TG_OP <> 'DELETE' THEN
                curr := {schema}.bm25_terms(NEW.title,NEW.description,NEW.story_terms_text,NEW.body);
                SELECT coalesce(sum(value::int),0) INTO new_len FROM jsonb_each_text(curr);
                INSERT INTO {schema}.bm25_doc VALUES(NEW.id,curr,new_len);
            END IF;
            UPDATE {schema}.bm25_corpus SET n=n+(curr IS NOT NULL)::int-(prev IS NOT NULL)::int,
                tokens=tokens+coalesce(new_len,0)-coalesce(old_len,0);
            INSERT INTO {schema}.bm25_df AS d
                SELECT k,1 FROM jsonb_object_keys(curr) k WHERE NOT coalesce(prev ? k,false)
                ON CONFLICT(term) DO UPDATE SET df=d.df+1;
            UPDATE {schema}.bm25_df SET df=df-1 WHERE term IN
                (SELECT k FROM jsonb_object_keys(prev) k WHERE NOT coalesce(curr ? k,false));
            DELETE FROM {schema}.bm25_df WHERE df=0 AND term IN (SELECT jsonb_object_keys(prev));
            RETURN NULL;
        END $$;
        CREATE TRIGGER bm25_write AFTER INSERT OR DELETE OR UPDATE OF id,title,description,story_terms_text,body
          ON {schema}.articles FOR EACH ROW EXECUTE FUNCTION {schema}.bm25_sync();
        CREATE TRIGGER bm25_clear AFTER TRUNCATE ON {schema}.articles
          FOR EACH STATEMENT EXECUTE FUNCTION {schema}.bm25_sync()
    """))


def rank_candidates(db, ids, terms, *, include_zero=False):
    """A missing document or missing DF is different from a genuine zero match."""
    clean_terms = [t for t in dict.fromkeys(str(x).lower() for x in (terms or [])) if 2 <= len(t) <= 100]
    if not ids or not clean_terms:
        return {}
    rows = db.execute(text("""
        SELECT d.id, coalesce(sum(ln(1+(c.n-f.df+0.5)/(f.df+0.5)) *
            (d.tf->>f.term)::float * (1+:k1) /
            ((d.tf->>f.term)::float + :k1*(1-:b+:b*d.dl*c.n::float/greatest(c.tokens,1)))), 0)
        FROM bm25_doc d CROSS JOIN bm25_corpus c
        LEFT JOIN unnest(CAST(:terms AS text[])) w(term) ON d.tf ? w.term
        LEFT JOIN bm25_df f ON f.term=w.term AND f.df BETWEEN 1 AND c.n
        WHERE d.id=ANY(:ids) AND c.n > 0 GROUP BY d.id
        HAVING count(w.term) = count(f.term)
    """), {"ids": ids, "terms": clean_terms, "k1": config.LIVE_BM25_K1,
           "b": config.LIVE_BM25_B})
    return {aid: float(score) for aid, score in rows if include_zero or score}


def score_live_pool(db, ids, terms):
    """Use one lexical scale for the whole pool, including the source."""
    words = list(dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", terms.lower())
                               if 2 <= len(w) <= 100))
    if not words or not ids:
        return None, "no_terms_or_candidates"
    try:
        with db.begin_nested():
            ready = db.scalar(text("""
                SELECT bool_and(to_regclass(format('%I.%I', current_schema(), t)) IS NOT NULL)
                FROM unnest(ARRAY['bm25_doc','bm25_df','bm25_corpus']) t
            """))
            if not ready:
                return None, "missing_tables"
            scores = rank_candidates(db, sorted(ids), words, include_zero=True)
    except DBAPIError as exc:
        if exc.connection_invalidated:
            raise
        return None, f"storage_error_{type(exc).__name__}"
    if scores.keys() != set(ids):
        return None, "incomplete_statistics"
    return scores, "active"


def load_idf_lookup(db, terms=None):
    """Return (idf_dict, corpus_n) from bm25_df/bm25_corpus when available, else (None, None)."""
    has_df = db.scalar(text("SELECT to_regclass(format('%I.bm25_df', current_schema())) IS NOT NULL"))
    if not has_df:
        return None, None
    corpus_n = int(db.scalar(text("SELECT coalesce(n, 0) FROM bm25_corpus LIMIT 1")) or 0)
    if corpus_n <= 0:
        return None, None
    if terms is not None:
        clean_terms = [t for t in dict.fromkeys(str(x).lower() for x in terms) if 2 <= len(t) <= 100]
        if not clean_terms:
            return {}, corpus_n
        rows = db.execute(text("""
            SELECT term, ln(1.0 + (:n - df + 0.5) / (df + 0.5)) AS idf
            FROM bm25_df WHERE term = ANY(:terms)
        """), {"n": corpus_n, "terms": clean_terms}).all()
    else:
        rows = db.execute(text("""
            SELECT term, ln(1.0 + (:n - df + 0.5) / (df + 0.5)) AS idf
            FROM bm25_df
        """), {"n": corpus_n}).all()
    return {r[0]: float(r[1]) for r in rows}, corpus_n
