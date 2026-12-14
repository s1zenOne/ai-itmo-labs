import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from aiohttp import ClientSession

from app.config import Settings
from app.llm import Model
from app.mcp_client import connect_tools
from app.routing import decide
from app.tool_contracts import INPUTS, ErrorResult


async def run(settings, output, after):
    raw = await asyncio.to_thread(Path("docs/evaluation/lab2-routing.json").read_text)
    data = json.loads(raw)
    context = data["evaluation_context"]
    now = datetime.fromisoformat(context["now"])
    previous = json.loads(after.read_text()) if after else None
    ids = (
        {
            row["id"]
            for row in previous["rows"]
            if not row["correct"] or row["result"] == "ambiguous"
        }
        if previous
        else None
    )
    cases = [case for case in data["cases"] if ids is None or case["id"] in ids]
    rows = []
    async with ClientSession() as session, connect_tools(settings, authenticated=False) as tools:
        llm = Model(session, settings)
        schemas = tools.schemas(set(INPUTS))
        if not schemas:
            raise RuntimeError("MCP discovery unavailable")
        await llm.complete(
            [{"role": "user", "content": 'Верни JSON {"status":"ok"}.'}],
            0.3,
            json_output=True,
        )
        for case in cases:
            route = await decide(
                llm,
                settings,
                case["query"],
                now,
                context["timezone"],
                schemas,
                [],
                0.3,
                refined=bool(previous),
            )
            expected, args = case["expected_action"], case["expected_arguments"]
            proposed = route.proposal.action if route.proposal else None
            raw_args = route.proposal.arguments if route.proposal else None
            accepted = route.accepted.model_dump(mode="json") if route.accepted else {}
            attempt, called, code, result = None, None, route.issue, "no_call"
            if route.action in {"get_schedule", "get_weather"} and route.accepted:
                attempt = route.action
                if attempt in tools.tools and tools.session is not None:
                    called = attempt
                reply = await tools.call(attempt, route.accepted, {"get_schedule", "get_weather"})
                result = reply.code if isinstance(reply, ErrorResult) else reply.status
            elif route.action == "add_reminder" and route.accepted:
                result = "eligible_for_confirmation"
            row = {
                "id": case["id"],
                "expected_action": expected,
                "expected_arguments": args,
                "proposed_action": proposed,
                "proposed_arguments": raw_args,
                "accepted_action": route.action,
                "accepted_arguments": accepted,
                "rejection_or_correction_code": code,
                "attempt": attempt,
                "mcp_call": called,
                "result": result,
                "model": settings.llm_model,
                "duration_ms": route.elapsed_ms,
                "input_tokens": route.completion.prompt_tokens if route.completion else None,
                "output_tokens": route.completion.completion_tokens if route.completion else None,
                "check_input_tokens": route.verification.prompt_tokens
                if route.verification
                else None,
                "check_output_tokens": route.verification.completion_tokens
                if route.verification
                else None,
                "correct_action": proposed == expected,
                "correct_arguments": accepted == args,
                "correct": proposed == expected and accepted == args,
            }
            rows.append(row)
            print(case["id"], proposed, route.action, result, row["correct"], flush=True)
    total_args = [row for row in rows if row["expected_arguments"]]
    report = {
        "date": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "model": settings.llm_model,
        "temperature": 0.3,
        "max_tokens": settings.llm_max_tokens,
        "context": context,
        "refined": bool(previous),
        "correct_actions": sum(row["correct_action"] for row in rows),
        "total": len(rows),
        "correct_arguments": sum(row["correct_arguments"] for row in total_args),
        "total_arguments": len(total_args),
        "rows": rows,
    }
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнить маршруты № 2 с методичкой.")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--after", type=Path)
    args = parser.parse_args()
    settings = Settings.load(args.env_file)
    settings.validate_llm()
    asyncio.run(run(settings, args.output, args.after))
