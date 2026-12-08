"""Small public settings store for deployment-wide operational configuration."""
import os

from dotenv import dotenv_values, set_key
import config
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


def on_render() -> bool:
    return os.getenv("RENDER", "").lower() == "true" or bool(os.getenv("RENDER_SERVICE_ID"))


def local_worker_url(role: str, url: str | None = None) -> str | None:
    # Separate files allow simultaneous live and precompute updates.
    path = config.ROOT / f".env.worker.{role}"
    if url is not None:
        set_key(str(path), "URL", url)
        return url
    return dotenv_values(path).get("URL") if path.exists() else None
