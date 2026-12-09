import asyncio
import hmac
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from aiohttp import ClientSession
from mcp import types
from mcp.server import Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from app.config import Settings
from app.data_sources import (
    SAMPLE_SCHEDULE,
    SourceError,
    current_weather,
    current_week,
    load_schedule,
    schedule_for,
    weather_at_place,
)
from app.db import create_pool
from app.materials import (
    CATALOG,
    MATERIAL_OUTPUT,
    SearchArgs,
    load_materials,
    material_catalog,
    search_materials,
)
from app.reminders import ReminderStore, signature
from app.tool_contracts import (
    DESCRIPTIONS,
    INPUTS,
    OUTPUTS,
    WEATHER_AT_OUTPUT,
    WEEK,
    ErrorResult,
    ReminderArgs,
    WeatherAtArgs,
)


def create_server(session: ClientSession, store: ReminderStore, settings: Settings, key: str):
    server = Server("itmo-student")
    path = Path(settings.schedule_source) if settings.schedule_source else SAMPLE_SCHEDULE
    inputs = {**INPUTS, "get_weather_at": WeatherAtArgs, "search_materials": SearchArgs}
    outputs = {**OUTPUTS, "get_weather_at": WEATHER_AT_OUTPUT, "search_materials": MATERIAL_OUTPUT}
    descriptions = {
        **DESCRIPTIONS,
        "get_weather_at": "Текущая погода по координатам подтверждённого города.",
        "search_materials": "Поиск обезличенного учебного материала по теме.",
    }

    @server.list_tools()
    async def tools():
        return [
            types.Tool(
                name=name,
                description=descriptions[name],
                inputSchema=contract.model_json_schema(),
                outputSchema=outputs[name].json_schema(),
            )
            for name, contract in inputs.items()
        ]

    @server.list_resources()
    async def resources():
        return [
            types.Resource(
                uri=WEEK,
                name="Расписание текущей недели",
                mimeType="application/json",
            ),
            types.Resource(uri=CATALOG, name="Учебные материалы", mimeType="application/json"),
        ]

    @server.read_resource()
    async def read_resource(uri):
        if str(uri) == CATALOG:
            catalog = material_catalog(await load_materials())
            return [ReadResourceContents(catalog.model_dump_json(), "application/json")]
        if str(uri) != WEEK:
            raise ValueError("unknown_resource")
        schedule = await load_schedule(path)
        result = current_week(schedule, datetime.now(UTC), settings.schedule_timezone)
        return [ReadResourceContents(result.model_dump_json(), "application/json")]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        schema = inputs.get(name)
        try:
            if schema is None:
                return ErrorResult(code="forbidden").model_dump(mode="json")
            args = schema.model_validate(arguments)
            if name == "get_weather":
                result = await current_weather(session, args.city)
            elif name == "get_weather_at":
                result = await weather_at_place(session, args.place)
            elif name == "get_schedule":
                result = schedule_for(
                    await load_schedule(path), args.date, settings.schedule_timezone
                )
            elif name == "search_materials":
                result = search_materials(await load_materials(), args)
            else:
                meta = server.request_context.meta
                result = await trusted_reminder(
                    store,
                    key,
                    meta.model_dump() if meta else {},
                    args,
                )
        except ValidationError:
            result = ErrorResult(code="invalid_arguments")
        except SourceError as exc:
            result = ErrorResult(code=exc.code)
        except OSError:
            result = ErrorResult(code="unavailable")
        return result.model_dump(mode="json")

    return server


async def trusted_reminder(store: ReminderStore, key: str, meta: dict, args: ReminderArgs):
    try:
        owner = meta["itmo_owner"]
        consent_id = UUID(meta["itmo_consent"])
        proof = meta["itmo_proof"]
        if not key or type(owner) is not int or not isinstance(proof, str):
            raise ValueError
        if not hmac.compare_digest(proof, signature(key, consent_id, owner)):
            raise ValueError
    except (TypeError, ValueError, KeyError, AttributeError):
        return ErrorResult(code="forbidden")
    return await store.execute(owner, consent_id, args, datetime.now(UTC))


async def main():
    env = os.environ
    settings = Settings(
        bot_token="",
        postgres_password=env.get("POSTGRES_PASSWORD", ""),
        postgres_host=env.get("POSTGRES_HOST", "127.0.0.1"),
        postgres_port=int(env.get("POSTGRES_PORT", "5432")),
        postgres_user=env.get("POSTGRES_USER", "bot"),
        postgres_db=env.get("POSTGRES_DB", "bot"),
        schedule_source=env.get("SCHEDULE_SOURCE", ""),
        schedule_timezone=env.get("SCHEDULE_TIMEZONE", "Europe/Moscow"),
    )
    pool = await create_pool(settings)
    try:
        async with ClientSession() as session, stdio_server() as (reader, writer):
            server = create_server(
                session, ReminderStore(pool), settings, env.get("ITMO_MCP_KEY", "")
            )
            await server.run(reader, writer, server.create_initialization_options())
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
