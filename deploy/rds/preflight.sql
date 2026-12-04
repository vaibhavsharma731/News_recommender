\set ON_ERROR_STOP on

-- A deployable database needs registered datasets, complete embeddings, and
-- saved recommendations plus the wider cache for every cached source article.
DO $$
DECLARE
  dataset record;
  article_count bigint;
  embedding_count bigint;
  recommendation_count bigint;
  candidate_count bigint;
BEGIN
  FOR dataset IN SELECT id, pipeline_type, schema_name FROM public.datasets LOOP
    EXECUTE format('SELECT count(*) FROM %I.articles', dataset.schema_name)
      INTO article_count;
    EXECUTE format(
      'SELECT count(*) FROM %I.articles WHERE embedding IS NOT NULL',
      dataset.schema_name
    ) INTO embedding_count;

    IF article_count = 0 THEN
      RAISE EXCEPTION 'Dataset % has no articles', dataset.id;
    END IF;
    IF embedding_count <> article_count THEN
      RAISE EXCEPTION 'Dataset % has %/% embeddings',
        dataset.id, embedding_count, article_count;
    END IF;

    RAISE NOTICE 'Dataset % (%): % articles, % embeddings',
      dataset.id, dataset.pipeline_type, article_count, embedding_count;

    IF dataset.pipeline_type = 'cached' THEN
      EXECUTE format(
        'SELECT count(*) FROM %I.article_recommendations',
        dataset.schema_name
      ) INTO recommendation_count;
      IF recommendation_count < article_count * 10 THEN
        RAISE EXCEPTION 'Cached dataset % has only % recommendations; expected at least %',
          dataset.id, recommendation_count, article_count * 10;
      END IF;

      EXECUTE format(
        'SELECT count(*) FROM %I.recommendation_candidate_cache',
        dataset.schema_name
      ) INTO candidate_count;
      IF candidate_count < article_count * 20 THEN
        RAISE EXCEPTION 'Cached dataset % has only % candidate rows; expected at least %',
          dataset.id, candidate_count, article_count * 20;
      END IF;
      RAISE NOTICE 'Cached dataset %: % recommendations, % candidate rows',
        dataset.id, recommendation_count, candidate_count;
    END IF;
  END LOOP;
END $$;

\echo 'RDS export preflight passed.'
