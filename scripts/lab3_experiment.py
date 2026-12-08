import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4
from zoneinfo import ZoneInfo

from aiohttp import ClientSession

from app.config import Settings
from app.db import create_pool, migrate
from app.dialog import DialogStore, Preferences, Turn
from app.llm import Model
from app.mcp_client import connect_tools
from app.notifications import NotificationStore
from app.specialists import AgentRequest, SpecializedConversation
from app.tool_contracts import Place
from app.traces import Trace, record_trace

DATASET = Path("docs/evaluation/lab3-routing.json")


async def run(settings, output, after):
    dataset = json.loads(await asyncio.to_thread(DATASET.read_text))
    context = dataset["evaluation_context"]
    now = datetime.fromisoformat(context["now"])
    previous = json.loads(await asyncio.to_thread(after.read_text)) if after else None
    ids = {row["id"] for row in previous["rows"] if not row["correct"]} if previous else None
    cases = [case for case in dataset["cases"] if ids is None or case["id"] in ids]
    synthetic_owner = -(uuid4().int % (2**62))
    pool = await create_pool(settings)
    await migrate(pool)
    notification_store = NotificationStore(pool)
    await notification_store.remember_chat(synthetic_owner, -80001)
    city = Place(
        name="Санкт-Петербург",
        country="Россия",
        region="Санкт-Петербург",
        latitude=59.9386,
        longitude=30.3141,
    )
    choices = await notification_store.city_options(synthetic_owner, [city], now)
    await notification_store.confirm_city(synthetic_owner, choices[0], now)
    rows = []
    try:
        async with (
            ClientSession() as session,
            connect_tools(settings, authenticated=False) as tools,
        ):
            model = Model(session, settings)
            await model.complete(
                [{"role": "user", "content": 'Верни JSON {"status":"ok"}.'}],
                0.3,
                json_output=True,
            )
            service = SpecializedConversation(
                DialogStore(pool),
                model,
                settings,
                tools,
                notifications=notification_store,
            )
            for index, case in enumerate(cases, 1):
                trace = Trace(synthetic_owner, "experiment", now)
                request = AgentRequest(
                    request_id=uuid4(),
                    trace_id=trace.id,
                    actor_id=synthetic_owner,
                    text=case["query"],
                    occurred_at=now,
                    timezone=context["timezone"],
                    intent="user_query",
                )
                start = monotonic()
                with record_trace(trace):
                    selected, result, action = await service.dispatch(
                        request,
                        Turn(0, Preferences("study", 0.3), []),
                        index,
                        refined=bool(previous),
                        measure=True,
                    )
                stages = [step for step in trace.spans if step.model_name]
                router = next(step for step in trace.spans if step.component == "router")
                actual = router.status
                row = {
                    "id": case["id"],
                    "expected_target": case["expected_target"],
                    "proposed_target": selected.target,
                    "observed_target": actual,
                    "confidence": selected.confidence,
                    "action": action,
                    "status": result.status,
                    "tools": result.used_tools,
                    "correct": actual == case["expected_target"],
                    "routing_ms": router.duration_ms,
                    "duration_ms": round((monotonic() - start) * 1000),
                    "input_tokens": sum(step.input_tokens or 0 for step in stages)
                    if any(step.input_tokens is not None for step in stages)
                    else None,
                    "output_tokens": sum(step.output_tokens or 0 for step in stages)
                    if any(step.output_tokens is not None for step in stages)
                    else None,
                    "model_statuses": [step.status for step in stages],
                }
                rows.append(row)
                print(case["id"], actual, row["status"], row["tools"], row["correct"], flush=True)
    finally:
        await pool.execute("DELETE FROM delivery_preferences WHERE user_id = $1", synthetic_owner)
        await pool.execute("DELETE FROM students WHERE user_id = $1", synthetic_owner)
        await pool.close()

    report = {
        "date": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "model": settings.llm_model,
        "temperature": 0.3,
        "max_tokens": settings.llm_max_tokens,
        "context": context,
        "refined": bool(previous),
        "correct": sum(row["correct"] for row in rows),
        "total": len(rows),
        "rows": rows,
    }
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнить маршруты № 3 с методичкой.")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--after", type=Path)
    args = parser.parse_args()
    settings = Settings.load(args.env_file)
    settings.validate_llm()
    asyncio.run(run(settings, args.output, args.after))
