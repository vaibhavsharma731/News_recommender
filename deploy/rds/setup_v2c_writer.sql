-- Run once as the database owner on the primary DB after queue initialization.
-- Execute as one transaction. The application account must own newsrec_runs.
DO $setup$
DECLARE
    writer_name text := 'newsrec_v2c_writer_' ||
        left(encode(sha256(convert_to(current_database()::text, 'UTF8')), 'hex'), 12);
BEGIN
    IF NOT EXISTS (SELECT FROM pg_database WHERE datname=current_database()
                   AND datdba=current_user::regrole::oid) THEN
        RAISE EXCEPTION 'Run as the database owner';
    END IF;
    IF to_regnamespace('newsrec_v2c_admin') IS NULL THEN
        CREATE SCHEMA newsrec_v2c_admin;
    ELSIF NOT EXISTS (SELECT FROM pg_namespace WHERE nspname='newsrec_v2c_admin'
                      AND nspowner=current_user::regrole::oid) THEN
        RAISE EXCEPTION 'Unexpected administrator schema owner';
    END IF;
    REVOKE ALL ON SCHEMA newsrec_v2c_admin FROM PUBLIC;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname=writer_name) THEN
        EXECUTE format('CREATE ROLE %I NOLOGIN NOINHERIT CONNECTION LIMIT 5',writer_name);
        EXECUTE format('COMMENT ON ROLE %I IS %L',writer_name,'NewsRec managed V2-C writer v1');
    ELSIF NOT EXISTS (SELECT FROM pg_roles WHERE rolname=writer_name AND NOT rolcanlogin
            AND shobj_description(oid,'pg_authid')='NewsRec managed V2-C writer v1') THEN
        RAISE EXCEPTION 'Refusing to adopt an existing or active login';
    END IF;
    EXECUTE format('GRANT CONNECT, TEMPORARY ON DATABASE %I TO %I',current_database(),writer_name);
    EXECUTE format('GRANT USAGE ON SCHEMA public TO %I',writer_name);
END;
$setup$;

-- No caller-supplied role, grants, arbitrary password text or unlimited expiry.
CREATE OR REPLACE FUNCTION newsrec_v2c_admin.rotate_writer(verifier text, deadline timestamptz)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, pg_temp AS $rotate$
DECLARE
    writer_name text := 'newsrec_v2c_writer_' ||
        left(encode(sha256(convert_to(current_database()::text, 'UTF8')), 'hex'), 12);
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles r WHERE rolname=writer_name
            AND shobj_description(oid,'pg_authid')='NewsRec managed V2-C writer v1'
            AND NOT (rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication OR rolbypassrls OR rolinherit)
            AND rolconnlimit=5 AND NOT EXISTS(SELECT FROM pg_auth_members WHERE member=r.oid)) THEN
        RAISE EXCEPTION 'Unexpected V2-C role properties';
    END IF;
    IF verifier IS NULL AND deadline IS NULL THEN
        EXECUTE format('ALTER ROLE %I NOLOGIN PASSWORD NULL',writer_name);
        PERFORM pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename=writer_name;
    ELSIF verifier ~ '^SCRAM-SHA-256[$][0-9]{4,6}:[A-Za-z0-9+/=]{16,64}[$][A-Za-z0-9+/=]{44}:[A-Za-z0-9+/=]{44}$'
          AND deadline > clock_timestamp() AND deadline <= clock_timestamp() + interval '12 hours' THEN
        EXECUTE format('ALTER ROLE %I LOGIN PASSWORD %L VALID UNTIL %L',writer_name,verifier,deadline);
    ELSE
        RAISE EXCEPTION 'Invalid V2-C login parameters';
    END IF;
END;
$rotate$;

REVOKE ALL ON FUNCTION newsrec_v2c_admin.rotate_writer(text,timestamptz) FROM PUBLIC;
DO $grant$
DECLARE
    app_name name := pg_get_userbyid((SELECT relowner FROM pg_class
                                     WHERE oid='public.newsrec_runs'::regclass));
BEGIN
    EXECUTE format('GRANT USAGE ON SCHEMA newsrec_v2c_admin TO %I',app_name);
    EXECUTE format('GRANT EXECUTE ON FUNCTION newsrec_v2c_admin.rotate_writer(text,timestamptz) TO %I',app_name);
END;
$grant$;
