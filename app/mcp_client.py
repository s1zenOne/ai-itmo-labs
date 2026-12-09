import asyncio
import json
import logging
import secrets
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from time import monotonic

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextResourceContents
from pydantic import AnyUrl, ValidationError

from app.config import Settings
from app.materials import CATALOG, MATERIAL_OUTPUT, Catalog
from app.reminders import Consent, signature
from app.tool_contracts import OUTPUTS, WEATHER_AT_OUTPUT, WEEK, ErrorResult, WeekResult
from app.traces import span

OUTPUT_CONTRACTS = {
    **OUTPUTS,
    "get_weather_at": WEATHER_AT_OUTPUT,
    "search_materials": MATERIAL_OUTPUT,
}
RESOURCE_CONTRACTS = {WEEK: WeekResult, CATALOG: Catalog}

logger = logging.getLogger(__name__)


def parameters(settings: Settings, key: str = "") -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env={
            "POSTGRES_HOST": settings.postgres_host,
            "POSTGRES_PORT": str(settings.postgres_port),
            "POSTGRES_USER": settings.postgres_user,
            "POSTGRES_PASSWORD": settings.postgres_password,
            "POSTGRES_DB": settings.postgres_db,
            "SCHEDULE_SOURCE": settings.schedule_source,
            "SCHEDULE_TIMEZONE": settings.schedule_timezone,
            "ITMO_MCP_KEY": key,
        },
    )


class ToolSession:
    def __init__(self, session: ClientSession | None = None, key: str = ""):
        self.session = session
        self.key = key
        self.tools = {}
        self.resources = set()
        self.refreshed_at = float("-inf")

    async def discover(self):
        if self.session is None:
            return
        self.refreshed_at = monotonic()
        try:
            tools = await self.session.list_tools()
            resources = await self.session.list_resources()
            self.tools = {tool.name: tool for tool in tools.tools}
            self.resources = {str(item.uri) for item in resources.resources}
        except Exception as exc:
            self.tools = {}
            self.resources = set()
            logger.warning("mcp.discovery result=unavailable cause=%s", type(exc).__name__)

    async def refresh(self):
        if monotonic() - self.refreshed_at > 30:
            await self.discover()

    async def watch(self):
        while True:
            await asyncio.sleep(30)
            await self.discover()

    def schemas(self, allowed: set[str]) -> dict[str, dict]:
        return {
            name: {"description": tool.description, "inputSchema": tool.inputSchema}
            for name, tool in self.tools.items()
            if name in allowed
        }

    async def call(self, name, args, allowed: set[str], *, consent: Consent | None = None):
        if name not in allowed or name not in OUTPUT_CONTRACTS:
            return ErrorResult(code="forbidden")
        if self.session is None or name not in self.tools:
            return ErrorResult(code="unavailable")
        meta = None
        if name == "add_reminder":
            if consent is None or not self.key or consent.approved_at is None:
                return ErrorResult(code="forbidden")
            meta = {
                "itmo_owner": consent.user_id,
                "itmo_consent": str(consent.id),
                "itmo_proof": signature(self.key, consent.id, consent.user_id),
            }
        with span("mcp", "call", tool=name) as step:
            try:
                reply = await self.session.call_tool(name, args.model_dump(mode="json"), meta=meta)
                if reply.isError:
                    result = ErrorResult(code="bad_response")
                else:
                    result = OUTPUT_CONTRACTS[name].validate_json(
                        json.dumps(reply.structuredContent)
                    )
            except ValidationError:
                result = ErrorResult(code="bad_response")
            except TimeoutError:
                result = ErrorResult(code="timeout")
            except Exception:
                result = ErrorResult(code="unavailable")
            step.status = result.code if isinstance(result, ErrorResult) else result.status
            return result

    async def resource(self, uri: str, allowed: set[str]):
        if uri not in allowed or uri not in RESOURCE_CONTRACTS:
            return ErrorResult(code="forbidden")
        if self.session is None or uri not in self.resources:
            return ErrorResult(code="unavailable")
        with span("mcp", "read", tool=uri) as step:
            try:
                contents = (await self.session.read_resource(AnyUrl(uri))).contents
                if len(contents) != 1 or not isinstance(contents[0], TextResourceContents):
                    result = ErrorResult(code="bad_response")
                else:
                    result = RESOURCE_CONTRACTS[uri].model_validate_json(contents[0].text)
            except ValidationError:
                result = ErrorResult(code="bad_response")
            except TimeoutError:
                result = ErrorResult(code="timeout")
            except Exception:
                result = ErrorResult(code="unavailable")
            step.status = result.code if isinstance(result, ErrorResult) else "ok"
            return result


@asynccontextmanager
async def connect_tools(settings: Settings, *, authenticated: bool = True):
    if not settings.mcp_enabled:
        yield ToolSession()
        return
    key = secrets.token_hex(32) if authenticated else ""
    async with AsyncExitStack() as stack:
        try:
            receiver, sender = await stack.enter_async_context(
                stdio_client(parameters(settings, key))
            )
            session = await stack.enter_async_context(
                ClientSession(
                    receiver,
                    sender,
                    read_timeout_seconds=timedelta(seconds=settings.mcp_timeout),
                )
            )
            await session.initialize()
        except Exception as exc:
            logger.warning("mcp.initialize result=unavailable cause=%s", type(exc).__name__)
            yield ToolSession()
            return
        client = ToolSession(session, key)
        await client.discover()
        watcher = asyncio.create_task(client.watch())
        try:
            yield client
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
