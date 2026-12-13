\set ON_ERROR_STOP on

-- Optional stricter check when the destination will use stored GLiNER signals.
\if :{?live_entity_version}
SELECT set_config('newsrec.expected_entity_version', :'live_entity_version', false) AS expected_version \gset
\endif

-- A deployable database needs registered datasets, complete embeddings, and
-- saved recommendations plus the wider cache for every cached source article.
DO $$
DECLARE
  dataset record;
  article_count bigint;
  embedding_count bigint;
  recommendation_count bigint;
  candidate_count bigint;
  expected_version text := nullif(current_setting('newsrec.expected_entity_version', true), '');
  invalid_count bigint;
BEGIN
  IF NOT EXISTS (SELECT FROM public.datasets) THEN
    RAISE EXCEPTION 'No registered datasets';
  END IF;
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
    ELSIF dataset.pipeline_type = 'live' THEN
      EXECUTE format($sql$
        SELECT count(*) FROM %1$I.articles a
        FULL JOIN %1$I.article_story_search s ON s.id = a.id
        WHERE a.id IS NULL OR s.id IS NULL
           OR s.date IS DISTINCT FROM a.date OR s.section IS DISTINCT FROM a.section
      $sql$, dataset.schema_name) INTO invalid_count;
      IF invalid_count > 0 THEN
        RAISE EXCEPTION 'Live dataset % has % missing, orphaned or outdated search rows',
          dataset.id, invalid_count;
      END IF;

      IF expected_version IS NOT NULL THEN
        EXECUTE format($sql$
          SELECT count(*) FROM %1$I.articles a
          FULL JOIN (
            SELECT article_id, count(*) AS n, bool_or(extraction_version IS DISTINCT FROM $1) AS stale
            FROM %1$I.article_entities GROUP BY article_id
          ) e ON e.article_id = a.id
          WHERE a.id IS NULL OR a.entity_signal_version IS DISTINCT FROM $1 OR e.stale
             OR a.entity_count IS DISTINCT FROM coalesce(e.n, 0)
             OR a.entity_extraction_status IS DISTINCT FROM
                CASE WHEN e.n > 0 THEN 'ok' ELSE 'no_entities' END
        $sql$, dataset.schema_name) INTO invalid_count USING expected_version;
        IF invalid_count > 0 THEN
          RAISE EXCEPTION 'Live dataset % has % inconsistent or incomplete entity records for %',
            dataset.id, invalid_count, expected_version;
        END IF;
        RAISE NOTICE 'Live dataset % passed entity checks for %', dataset.id, expected_version;
      END IF;
    END IF;
  END LOOP;
END $$;

\echo 'RDS export preflight passed.'
