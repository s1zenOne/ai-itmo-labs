import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from time import monotonic
from uuid import UUID, uuid4

KNOWN_TOOLS = {
    "get_weather",
    "get_weather_at",
    "get_schedule",
    "add_reminder",
    "search_materials",
    "schedule://current-week",
    "materials://catalog",
}

TRACE_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9/._:@+\-]{0,119}")


@dataclass
class Span:
    component: str
    operation: str
    span_id: UUID = field(default_factory=uuid4)
    parent_span_id: UUID | None = None
    status: str = "ok"
    duration_ms: int = 0
    tool_name: str | None = None
    model_name: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    confidence: float | None = None


@dataclass
class Trace:
    owner: int
    kind: str
    occurred_at: datetime
    id: UUID = field(default_factory=uuid4)
    spans: list[Span] = field(default_factory=list)


current_trace: ContextVar[Trace | None] = ContextVar("current_trace", default=None)
current_span_id: ContextVar[UUID | None] = ContextVar("current_span_id", default=None)


@contextmanager
def record_trace(trace: Trace):
    token = current_trace.set(trace)
    parent = current_span_id.set(None)
    try:
        yield trace
    finally:
        current_span_id.reset(parent)
        current_trace.reset(token)


@contextmanager
def span(component: str, operation: str, *, tool: str | None = None, model: str | None = None):
    entry = Span(
        parent_span_id=current_span_id.get(),
        component=component,
        operation=operation,
        tool_name=tool if tool in KNOWN_TOOLS else None,
        model_name=model if model and TRACE_MODEL.fullmatch(model) else None,
    )
    trace = current_trace.get()
    if trace is not None:
        trace.spans.append(entry)
    token = current_span_id.set(entry.span_id)
    start = monotonic()
    try:
        yield entry
    except BaseException:
        if entry.status == "ok":
            entry.status = "error"
        raise
    finally:
        current_span_id.reset(token)
        entry.duration_ms = round((monotonic() - start) * 1000)


class TraceStore:
    def __init__(self, pool):
        self.pool = pool

    async def save(self, trace: Trace):
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                "INSERT INTO traces (id, user_id, occurred_at, kind) VALUES ($1, $2, $3, $4)",
                trace.id,
                trace.owner,
                trace.occurred_at,
                trace.kind,
            )
            await connection.executemany(
                """INSERT INTO trace_spans (
                       trace_id, position, component, operation, status, duration_ms, tool_name,
                       model_name, input_tokens, output_tokens, confidence, span_id, parent_span_id
                   ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)""",
                [
                    (
                        trace.id,
                        i,
                        item.component,
                        item.operation,
                        item.status,
                        item.duration_ms,
                        item.tool_name,
                        item.model_name,
                        item.input_tokens,
                        item.output_tokens,
                        item.confidence,
                        item.span_id,
                        item.parent_span_id,
                    )
                    for i, item in enumerate(trace.spans, 1)
                ],
            )

    async def render(self, user_id: int, trace_id: UUID | None) -> str:
        trace = await self.pool.fetchrow(
            """SELECT id, kind, occurred_at FROM traces
               WHERE user_id = $1 AND ($2::uuid IS NULL OR id = $2)
               ORDER BY occurred_at DESC LIMIT 1""",
            user_id,
            trace_id,
        )
        if trace is None:
            return "Трасса не найдена."
        steps = await self.pool.fetch(
            """SELECT s.* FROM trace_spans s JOIN traces t ON t.id = s.trace_id
               WHERE t.id = $1 AND t.user_id = $2 ORDER BY s.position""",
            trace["id"],
            user_id,
        )
        result = [f"Трасса {trace['id']} · {trace['kind']}\n{trace['occurred_at'].isoformat()}"]
        by_id = {item["span_id"]: item for item in steps}
        for item in steps:
            line = (
                f"{item['position']}. {item['component']}/{item['operation']} — "
                f"{item['status']}, {item['duration_ms']} мс"
            )
            if parent := by_id.get(item["parent_span_id"]):
                line += (
                    f" · этап {parent['position']} ({parent['component']}/{parent['operation']})"
                )
            if item["tool_name"]:
                line += f" · {item['tool_name']}"
            if item["model_name"]:
                counts = [
                    str(item[key]) if item[key] is not None else "—"
                    for key in ("input_tokens", "output_tokens")
                ]
                line += f" · {item['model_name']} · токены {' / '.join(counts)}"
            if item["confidence"] is not None:
                line += f" · уверенность {item['confidence']:.2f}"
            result.append(line)
        return "\n".join(result)
