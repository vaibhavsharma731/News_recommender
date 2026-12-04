\set ON_ERROR_STOP on

\if :{?reader_password}
\else
  \echo 'Missing reader_password. Run with: -v reader_password="a-long-random-password"'
  \quit
\endif

-- Re-running this file is safe: create the role once, then rotate its password.
SELECT 'CREATE ROLE newsrec_reader LOGIN'
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'newsrec_reader')
\gexec

SELECT format(
  'ALTER ROLE newsrec_reader LOGIN PASSWORD %L CONNECTION LIMIT 10',
  :'reader_password'
)
\gexec

ALTER ROLE newsrec_reader SET default_transaction_read_only = on;
ALTER ROLE newsrec_reader SET statement_timeout = '30s';

SELECT format(
  'GRANT CONNECT ON DATABASE %I TO newsrec_reader',
  current_database()
)
\gexec

GRANT USAGE ON SCHEMA public TO newsrec_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO newsrec_reader;

-- Dataset schemas have validated names in public.datasets. Grant every currently
-- registered live and cached schema to the viewer account.
SELECT format('GRANT USAGE ON SCHEMA %I TO newsrec_reader', schema_name)
FROM public.datasets
\gexec
SELECT format(
  'GRANT SELECT ON ALL TABLES IN SCHEMA %I TO newsrec_reader',
  schema_name
)
FROM public.datasets
\gexec
