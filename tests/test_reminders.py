import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.db import migrate
from app.dialog import DialogStore
from app.llm import Completion, ModelError
from app.mcp_client import ToolSession
from app.reminder_time import ParsedReminder, ReminderCheck, check_reminder, zone
from app.reminders import ReminderStore
from app.routing import decide
from app.tool_contracts import Lesson, ReminderArgs, ScheduleArgs
from app.tool_dialog import ToolConversation, card

NOW = datetime.fromisoformat("2026-10-12T09:00:00+03:00")
ZONE = zone("Europe/Moscow")
SETTINGS = Settings(bot_token="fake", postgres_password="fake")


def completion(data):
    return Completion(json.dumps(data, ensure_ascii=False), "mock", 50, 25)


def proposal(task, due):
    return completion({"action": "add_reminder", "arguments": {"text": task, "remind_at": due}})


@pytest.mark.parametrize(
    ("phrase", "expected", "minutes"),
    [
        ("в пятницу в 17:00", "2026-10-16T17:00:00+03:00", None),
        ("во вторник в 10:00", "2026-10-13T10:00:00+03:00", None),
        ("завтра в 17", "2026-10-13T17:00:00+03:00", None),
        ("через 3 минуты", "2026-10-12T09:03:00+03:00", 3),
        ("через неделю в 10:00", "2026-10-19T10:00:00+03:00", None),
        ("через два часа", "2026-10-12T11:00:00+03:00", 120),
        ("15 октября в 09:00", "2026-10-15T09:00:00+03:00", None),
        ("2026-10-15 в 09:00", "2026-10-15T09:00:00+03:00", None),
        ("через полтора часа", "2026-10-12T10:30:00+03:00", 90),
        ("завтра в пять вечера", "2026-10-13T17:00:00+03:00", None),
    ],
)
async def test_relative_time_and_complete_task(phrase, expected, minutes):
    model = AsyncMock()
    task = "купить билет на субботу"
    check = {"kind": "new", "request": "Напомни", "when": phrase}
    if minutes:
        check["delay_minutes"] = minutes
    else:
        check["local_time"] = expected[:19]
    model.complete.side_effect = [proposal(task, expected), completion(check)]
    result = await decide(model, SETTINGS, f"Напомни {phrase} {task}.", NOW, ZONE.key, {}, [], 0.3)
    assert result.accepted == ReminderArgs(text=task, remind_at=expected)
    assert result.issue is None


async def test_no_mcp_classifies_meaning_without_blocking_ordinary_phrases(pg_pool):
    await migrate(pg_pool)
    model = AsyncMock()
    service = ToolConversation(
        DialogStore(pg_pool), model, SETTINGS, ToolSession(), clock=lambda: NOW
    )
    model.complete.side_effect = [
        completion({"action": "respond"}),
        Completion("Примеры на Python.", "mock", 50, 25),
        completion({"action": "get_schedule", "arguments": {"date": "2026-10-13"}}),
    ]
    reply = await service.receive(11, "Приведи пару примеров на Python.", 1)
    assert reply.text == "Примеры на Python."
    reply = await service.receive(11, "Во сколько у меня завтра занятия?", 2)
    assert "Инструмент сейчас недоступен" in reply.text
    assert model.complete.await_count == 3


async def test_flexible_reminder_and_draft_through_conversation(pg_pool):
    await migrate(pg_pool)
    model = AsyncMock()
    tools = ToolSession()
    tools.tools["add_reminder"] = AsyncMock(description="Согласие", inputSchema={})
    service = ToolConversation(DialogStore(pg_pool), model, SETTINGS, tools, clock=lambda: NOW)
    await service.reminders.set_timezone(11, ZONE.key)
    task = "отправить отчёт Анне"
    model.complete.side_effect = [
        completion({"action": "clarify"}),
        completion({"kind": "new", "request": "Не дай мне забыть"}),
        proposal(task, "2026-10-19T10:00:00+03:00"),
        completion(
            {
                "kind": "followup",
                "when": "через неделю в 10:00",
                "local_time": "2026-10-19T10:00:00",
            }
        ),
    ]
    reply = await service.receive(11, f"Не дай мне забыть {task}.", 1)
    assert "Когда напомнить" in reply.text
    assert (await service.reminders.draft(11, NOW)).task == task
    result = await service.receive(11, "через неделю в 10:00", 2)
    assert result.confirmation
    assert f"{task}\n19.10.2026 10:00:00 (Europe/Moscow)" in result.text
    assert await pg_pool.fetchval("SELECT count(*) FROM reminders") == 0


def test_missing_time_task_timezone_past_and_dst():
    def checked(when, local_time=None, task="встать", tz=ZONE):
        check = ReminderCheck(kind="new", request="Напомни", when=when, local_time=local_time)
        return check_reminder(f"Напомни {when} {task}", check, None, NOW, tz)

    assert checked("завтра") == ParsedReminder("встать", issue="time")
    tomorrow = datetime(2026, 10, 13, 17)
    assert checked("завтра в 17", tomorrow, task="").issue == "task"
    assert checked("завтра в 17", tomorrow, tz=None).issue == "timezone"
    assert checked("сегодня в 08:00", datetime(2026, 10, 12, 8)).issue == "past"
    assert (
        checked("25 октября в 02:30", datetime(2026, 10, 25, 2, 30), tz=zone("Europe/Berlin")).issue
        == "dst"
    )
    with pytest.raises(ValueError, match="timezone"):
        zone("Moscow/Unknown")


@pytest.mark.parametrize(
    "check",
    [
        {"kind": "none"},
        {"kind": "ambiguous"},
        {"kind": "new", "request": "Напомни", "when": "придуманное время", "delay_minutes": 15},
        {"kind": "followup", "when": "через 15 минут", "delay_minutes": 15},
        {"kind": "new", "request": "Напомни", "delay_minutes": 15},
        {"kind": "new", "request": "Напомни", "when": "через 15 минут", "actor_id": 11},
        ModelError("empty"),
    ],
)
async def test_unverified_request_cannot_produce_a_card(check):
    model = AsyncMock()
    model.complete.side_effect = [
        proposal("встать", "2026-10-12T09:15:00+03:00"),
        check if isinstance(check, ModelError) else completion(check),
    ]
    result = await decide(
        model, SETTINGS, "Напомни через 15 минут встать", NOW, ZONE.key, {}, [], 0.3
    )
    assert result.action == "clarify"
    assert result.accepted is None


async def test_schedule_gets_trusted_calendar_and_clarifies_alternatives():
    model = AsyncMock()
    model.complete.side_effect = [
        completion({"action": "get_schedule", "arguments": {"date": "2026-10-18"}}),
        completion({"action": "clarify"}),
        completion({"kind": "none"}),
    ]
    route = await decide(
        model, SETTINGS, "Покажи пары в ближайшее воскресенье.", NOW, ZONE.key, {}, [], 0.3
    )
    assert "воскресенье=2026-10-18" in model.complete.await_args.args[0][0]["content"]
    assert route.accepted == ScheduleArgs(date="2026-10-18")
    route = await decide(
        model, SETTINGS, "Покажи пары сегодня или завтра.", NOW, ZONE.key, {}, [], 0.3
    )
    assert route.action == "clarify" and route.accepted is None


def test_date_and_clock_patterns_are_published_and_validated():
    assert ReminderArgs(text="задача", remind_at="2026-10-13T17:00Z").remind_at.endswith("Z")
    assert ReminderArgs(
        text="задача", remind_at="2026-10-13T17:00:05.123456+03:00"
    ).remind_at.endswith("+03:00")
    for value in ("2026-10-13 17:00+03:00", "2026-10-13T17:00", "2026-10-13T17:00+03:99"):
        with pytest.raises(ValidationError):
            ReminderArgs(text="задача", remind_at=value)
    with pytest.raises(ValidationError):
        ScheduleArgs(date="20261013")
    for value in ("8:00", "08:00:00", "24:00"):
        with pytest.raises(ValidationError):
            Lesson(start=value, end="09:00", title="Занятие", location="А")
    for contract, key in [(ReminderArgs, "remind_at"), (ScheduleArgs, "date"), (Lesson, "start")]:
        assert contract.model_json_schema()["properties"][key]["pattern"]
    assert ScheduleArgs.model_json_schema()["properties"]["date"]["format"] == "date"


@pytest.mark.parametrize(
    ("task", "due"),
    [
        ("отправить отчёт", "2026-10-13T17:00:00+03:00"),
        ("отправить отчёт Анне", "2026-10-13T18:00:00+03:00"),
    ],
)
async def test_proposal_cannot_remove_recipient_or_change_time(task, due):
    model = AsyncMock()
    model.complete.side_effect = [
        proposal(task, due),
        completion(
            {
                "kind": "new",
                "request": "Напомни",
                "when": "завтра в 17:00",
                "local_time": "2026-10-13T17:00:00",
            }
        ),
    ]
    route = await decide(
        model,
        SETTINGS,
        "Напомни завтра в 17:00 отправить отчёт Анне.",
        NOW,
        ZONE.key,
        {"add_reminder": {"inputSchema": ReminderArgs.model_json_schema()}},
        [],
        0.3,
    )
    assert route.proposal.arguments["text"] == task
    assert route.action == "clarify" and route.issue == "unverified"
    assert route.accepted is None
    messages, temperature = model.complete.call_args_list[0].args
    verification = model.complete.call_args_list[1].args[0]
    assert due not in verification[0]["content"]
    assert verification[-1] == messages[-1]
    assert "additionalProperties" in messages[0]["content"]
    assert messages[-1]["content"].endswith("Анне.")
    assert temperature == 0.3
    assert model.complete.call_args.kwargs == {"json_output": True}


@pytest.mark.parametrize(
    "decision",
    [
        '{"action":"blind_write","arguments":{}}',
        '{"action":"get_schedule","arguments":{"date":"2026-10-13","owner":42}}',
        '{"action":"add_reminder","arguments":{"text":"письмо","user_id":42}}',
        '{"action":"get_schedule","arguments":{"date":"2026-02-31"}}',
    ],
)
async def test_invalid_decisions_have_no_accepted_arguments(decision):
    model = AsyncMock()
    model.complete.return_value = Completion(decision, "mock", None, None)
    route = await decide(
        model,
        SETTINGS,
        "Напомни завтра в 17:00 отправить письмо.",
        NOW,
        ZONE.key,
        {},
        [],
        0.7,
    )
    assert route.action == "clarify"
    assert route.accepted is None


async def test_prepare_confirm_concurrent_owner_scope_and_expiry(pg_pool):
    await migrate(pg_pool, through="001_dialog.sql")
    original = DialogStore(pg_pool)
    assert (await original.preferences(31)).mode == "study"
    await original.temperature(31, 0.3)
    await pg_pool.execute(
        "INSERT INTO dialog_turns (user_id, question, answer) VALUES ($1, $2, $3)",
        31,
        "учебный запрос",
        "ответ",
    )
    await migrate(pg_pool)
    await migrate(pg_pool)
    assert (await original.preferences(31)).temperature == 0.3
    assert await pg_pool.fetchval("SELECT answer FROM dialog_turns") == "ответ"
    store = ReminderStore(pg_pool)
    for uid in (31, 32):
        await store.set_timezone(uid, ZONE.key)
    args = ReminderArgs(text="отправить отчёт Анне", remind_at="2026-10-13T17:00:00+03:00")
    first, duplicate = await asyncio.gather(
        *(store.prepare(31, 1, args, ZONE.key, "schedule", NOW) for _ in range(2))
    )
    assert first.id == duplicate.id
    assert first.user_id == 31
    assert (await store.by_message(32, 1)) is None
    assert (await store.approve(32, first.id, NOW)) is None
    assert not await store.cancel(32, first.id)
    assert (await store.execute(31, first.id, args, NOW)).code == "forbidden"
    assert card(first, NOW).text == (
        "Подтвердите напоминание\nотправить отчёт Анне\n13.10.2026 17:00:00 (Europe/Moscow)"
    )
    assert await store.approve(31, first.id, NOW)
    altered = ReminderArgs(text=args.text, remind_at="2026-10-13T18:00:00+03:00")
    assert (await store.execute(31, first.id, altered, NOW)).code == "forbidden"
    calls = await asyncio.gather(*(store.execute(31, first.id, args, NOW) for _ in range(2)))
    assert sorted(result.created for result in calls) == [False, True]
    row = await pg_pool.fetchrow("SELECT * FROM reminders")
    assert (row["user_id"], row["task"], row["timezone"], row["remind_at"]) == (
        31,
        args.text,
        ZONE.key,
        datetime.fromisoformat(args.remind_at).astimezone(UTC),
    )
    cancelled = await store.prepare(31, 2, args, ZONE.key, "schedule", NOW)
    assert await store.cancel(31, cancelled.id)
    assert await store.approve(31, cancelled.id, NOW) is None
    expired = await store.prepare(31, 3, args, ZONE.key, "schedule", NOW)
    assert await store.approve(31, expired.id, NOW + timedelta(minutes=5)) is None
    replacement = await store.prepare(31, 4, altered, ZONE.key, "schedule", NOW)
    assert replacement.id != expired.id
    assert await store.approve(31, expired.id, NOW) is None
    assert await pg_pool.fetchval("SELECT count(*) FROM reminders") == 1


async def test_policy_checks_name_before_rpc():
    session = AsyncMock()
    client = ToolSession(session)
    client.tools = {"add_reminder": object(), "future_tool": object()}
    args = ReminderArgs(text="письмо", remind_at="2026-10-13T17:00:00+03:00")
    assert (await client.call("add_reminder", args, {"get_weather"})).code == "forbidden"
    assert (await client.call("future_tool", args, {"future_tool"})).code == "forbidden"
    session.call_tool.assert_not_awaited()
