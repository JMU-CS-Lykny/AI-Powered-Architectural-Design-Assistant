"""SQLAlchemy async session (PostgreSQL) with SQLite fallback for tests."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def _engine_url() -> str:
    settings = get_settings()
    url = settings.database_url
    # Local/test fallback when Postgres is not running
    if settings.app_env == "test" or url.startswith("sqlite"):
        return url if "aiosqlite" in url else "sqlite+aiosqlite:///:memory:"
    return url


settings = get_settings()
engine = create_async_engine(_engine_url(), echo=settings.debug and settings.app_env != "test")
SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def init_db() -> None:
    from app.database import models  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        yield session
