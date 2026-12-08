import os
from uuid import uuid4

import asyncpg
import pytest


@pytest.fixture
async def pg_pool():
    dsn = os.getenv("ITMO_TEST_DSN")
    if not dsn:
        pytest.skip("ITMO_TEST_DSN is required for application PostgreSQL integration")
    schema = f"test_{uuid4().hex}"
    connection = await asyncpg.connect(dsn)
    try:
        await connection.execute(f"CREATE SCHEMA {schema}")
        async with asyncpg.create_pool(
            dsn, min_size=1, max_size=5, server_settings={"search_path": schema}
        ) as pool:
            yield pool
    finally:
        await connection.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        await connection.close()
