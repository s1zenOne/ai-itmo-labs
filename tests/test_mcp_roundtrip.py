import asyncio
import json
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl

from app.config import Settings
from app.db import create_pool, migrate
from app.mcp_client import connect_tools, parameters
from app.reminder_time import zone
from app.reminders import ReminderStore
from app.tool_contracts import WEEK, ReminderArgs


async def test_real_mcp_independent_client_and_authorized_confirmation():
    dsn = os.getenv("ITMO_TEST_DSN")
    if not dsn:
        pytest.skip("ITMO_TEST_DSN required for stdio with the application PostgreSQL")
    url = urlsplit(dsn)
    settings = replace(
        Settings(bot_token="fake", postgres_password=url.password),
        postgres_host=url.hostname,
        postgres_port=url.port,
        postgres_user=url.username,
        postgres_db=url.path[1:],
    )
    pool = await create_pool(settings)
    await migrate(pool)
    owner = -(uuid4().int % (2**62))
    store = ReminderStore(pool)
    await store.set_timezone(owner, "Europe/Moscow")
    now = datetime.now(UTC)
    time = (now + timedelta(minutes=30)).astimezone(zone("Europe/Moscow"))
    args = ReminderArgs(text="вернуть книгу", remind_at=time.isoformat())
    consent = await store.prepare(owner, 1, args, "Europe/Moscow", "schedule", now)
    try:
        async with (
            stdio_client(parameters(settings)) as (read, write),
            ClientSession(read, write, read_timeout_seconds=timedelta(seconds=5)) as independent,
        ):
            await independent.initialize()
            tools = (await independent.list_tools()).tools
            names = {tool.name for tool in tools}
            assert {"get_weather", "get_weather_at", "get_schedule", "add_reminder"} <= names
            assert all(tool.inputSchema and tool.outputSchema for tool in tools)
            schemas = {tool.name: tool.inputSchema["properties"] for tool in tools}
            assert schemas["get_schedule"]["date"]["pattern"]
            assert schemas["add_reminder"]["remind_at"]["pattern"]
            resources = (await independent.list_resources()).resources
            assert WEEK in {str(resource.uri) for resource in resources}
            week = await independent.read_resource(AnyUrl(WEEK))
            assert len(json.loads(week.contents[0].text)["days"]) == 7
            date = await independent.call_tool("get_schedule", {"date": "2026-10-12"})
            assert date.structuredContent["lessons"][0]["title"] == "Введение в Python"
            invalid = await independent.call_tool(
                "get_weather_at",
                {
                    "place": {
                        "name": "Москва",
                        "region": "Москва",
                        "country": "Россия",
                        "latitude": 91,
                        "longitude": 37.61781,
                    }
                },
            )
            assert invalid.structuredContent == {"status": "error", "code": "invalid_arguments"}
            denied = await independent.call_tool("add_reminder", args.model_dump())
            assert denied.structuredContent == {"status": "error", "code": "forbidden"}
            assert (
                await pool.fetchval("SELECT count(*) FROM reminders WHERE user_id = $1", owner) == 0
            )
        approved = await store.approve(owner, consent.id, now)
        async with connect_tools(settings) as client:
            results = await asyncio.gather(
                *[
                    client.call("add_reminder", args, {"add_reminder"}, consent=approved)
                    for _ in range(2)
                ]
            )
            assert sorted(result.created for result in results) == [False, True]
            assert all(result.id == str(consent.id) for result in results)
        assert await pool.fetchval("SELECT count(*) FROM reminders WHERE user_id = $1", owner) == 1
    finally:
        await pool.execute("DELETE FROM reminders WHERE user_id = $1", owner)
        await pool.execute("DELETE FROM confirmations WHERE user_id = $1", owner)
        await pool.execute("DELETE FROM students WHERE user_id = $1", owner)
        await pool.close()
