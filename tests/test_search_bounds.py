"""Search normalization bounds share one query per store and schema."""

from datetime import datetime

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from api import server


def test_bounds_query_count_and_store_isolation(monkeypatch):
    monkeypatch.setattr(server, "_schema_bounds_cache", {})
    primary = create_engine("sqlite://")
    cached = create_engine("sqlite://")
    reads = []

    def record_select(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            reads.append(connection.engine)

    try:
        for engine in (primary, cached):
            with engine.begin() as conn:
                conn.exec_driver_sql("CREATE TABLE articles (page_views INTEGER, date TIMESTAMP)")
            event.listen(engine, "before_cursor_execute", record_select)
        with primary.begin() as conn:
            conn.exec_driver_sql(
                "INSERT INTO articles VALUES (32, '2026-01-01'), (10, '2026-02-01')"
            )

        for _ in range(2):
            with Session(primary) as db:
                assert server._get_schema_bounds(db, "public") == (32, datetime(2026, 2, 1))
            with Session(cached) as db:
                assert server._get_schema_bounds(db, "public") == (1, None)
        assert reads == [primary, cached]
    finally:
        primary.dispose()
        cached.dispose()
