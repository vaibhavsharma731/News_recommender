"""Small public settings store for deployment-wide operational configuration."""
from sqlalchemy import text
from sqlalchemy.orm import Session


def _ensure_table(db: Session) -> None:
    db.execute(text("""
        CREATE TABLE IF NOT EXISTS public.runtime_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """))


def get_runtime_setting(db: Session, key: str) -> str | None:
    _ensure_table(db)
    return db.execute(
        text("SELECT value FROM public.runtime_settings WHERE key = :key"),
        {"key": key},
    ).scalar_one_or_none()


def set_runtime_setting(db: Session, key: str, value: str) -> None:
    _ensure_table(db)
    db.execute(text("""
        INSERT INTO public.runtime_settings (key, value, updated_at)
        VALUES (:key, :value, now())
        ON CONFLICT (key) DO UPDATE
        SET value = EXCLUDED.value, updated_at = now()
    """), {"key": key, "value": value})
    db.commit()
