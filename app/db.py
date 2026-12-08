import asyncio
from pathlib import Path

import asyncpg

from app.config import Settings


async def create_pool(settings: Settings) -> asyncpg.Pool:
    # Небольшого пула достаточно для учебной ВМ. Таблицы добавляют студенты.
    pool = await asyncpg.create_pool(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        min_size=1,
        max_size=5,
        timeout=5,
        command_timeout=5,
    )
    try:
        await pool.fetchval("SELECT 1", timeout=3)
    except BaseException:
        await pool.close()
        raise
    return pool


async def migrate(pool: asyncpg.Pool, *, through: str | None = None) -> None:
    directory = Path(__file__).with_name("migrations")
    async with pool.acquire() as connection, connection.transaction():
        await connection.execute("SELECT pg_advisory_xact_lock(304116921)")
        await connection.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
               filename text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"""
        )
        for path in sorted(directory.glob("*.sql")):
            if through is not None and path.name > through:
                break
            if await connection.fetchval(
                "SELECT 1 FROM schema_migrations WHERE filename = $1", path.name
            ):
                continue
            await connection.execute(await asyncio.to_thread(path.read_text, encoding="utf-8"))
            await connection.execute(
                "INSERT INTO schema_migrations (filename) VALUES ($1)", path.name
            )
