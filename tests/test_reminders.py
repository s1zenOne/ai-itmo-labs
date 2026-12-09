import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.db import migrate
from app.dialog import DialogStore
from app.llm import Completion
from app.mcp_client import ToolSession
from app.reminder_time import ParsedReminder, parse_reminder, zone
from app.reminders import ReminderStore
from app.routing import decide
from app.tool_contracts import Lesson, ReminderArgs, ScheduleArgs
from app.tool_dialog import card

NOW = datetime.fromisoformat("2026-10-12T09:00:00+03:00")
ZONE = zone("Europe/Moscow")
SETTINGS = Settings(bot_token="fake", postgres_password="fake")


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("в пятницу в 17:00", "2026-10-16T17:00:00+03:00"),
        ("во вторник в 10:00", "2026-10-13T10:00:00+03:00"),
        ("завтра в 17", "2026-10-13T17:00:00+03:00"),
        ("через 3 минуты", "2026-10-12T09:03:00+03:00"),
        ("через неделю в 10:00", "2026-10-19T10:00:00+03:00"),
        ("через два часа", "2026-10-12T11:00:00+03:00"),
        ("15 октября в 09:00", "2026-10-15T09:00:00+03:00"),
        ("2026-10-15 в 09:00", "2026-10-15T09:00:00+03:00"),
    ],
)
def test_relative_time_and_complete_task(phrase, expected):
    result = parse_reminder(f"Напомни {phrase} купить билет на субботу.", NOW, ZONE)
    assert result.task == "купить билет на субботу"
    assert result.remind_at.isoformat() == expected
    assert result.issue is None


def test_followup_retains_complete_task_and_rejects_bad_time():
    draft = parse_reminder("Напомни отправить отчёт Анне", NOW, ZONE)
    assert draft == ParsedReminder("отправить отчёт Анне", issue="time")
    resolved = parse_reminder("через неделю в 10:00", NOW, ZONE, draft)
    assert resolved.task == draft.task
    assert resolved.remind_at.isoformat() == "2026-10-19T10:00:00+03:00"
    assert parse_reminder("Напомни завтра перевести деньги", NOW, ZONE).issue == "time"
    assert parse_reminder("Напомни завтра в 17:00", NOW, ZONE).issue == "task"
    assert parse_reminder("Напомни сегодня в 08:00 встать", NOW, ZONE).issue == "past"
    assert parse_reminder("Напомни завтра в 17:00 встать", NOW, None).issue == "timezone"
    berlin = zone("Europe/Berlin")
    assert parse_reminder("Напомни 25 октября в 02:30 встать", NOW, berlin).issue == "dst"
    with pytest.raises(ValueError, match="timezone"):
        zone("Moscow/Unknown")


def test_reminder_tokens_keep_task_and_require_one_unambiguous_time():
    parsed = parse_reminder("Напомни: завтра в 17:00, отправить отчёт Анне.", NOW, ZONE)
    assert parsed == ParsedReminder(
        "отправить отчёт Анне", datetime.fromisoformat("2026-10-13T17:00:00+03:00")
    )
    assert parse_reminder("Не напомни завтра в 17:00 про отчёт.", NOW, ZONE) is None
    for query in (
        "Напомни завтра в 17:00 или в 18:00 проверить отчёт.",
        "Напомни 31 февраля в 18:00 проверить отчёт.",
        "Напомни завтра в 5 вечера проверить отчёт.",
    ):
        parsed = parse_reminder(query, NOW, ZONE)
        assert parsed.issue == "ambiguous"
        assert parsed.remind_at is None


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Покажи пары в ближайшее воскресенье.", "2026-10-18"),
        ("Покажи пары сегодня или завтра.", None),
    ],
)
async def test_schedule_date_is_grounded_in_calendar_words(query, expected):
    model = AsyncMock()
    model.complete.return_value = Completion(
        '{"action":"get_schedule","arguments":{"date":"2026-10-20"}}', "mock", 50, 25
    )
    decision = await decide(model, SETTINGS, query, NOW, ZONE.key, {}, [], 0.3)
    if expected is None:
        assert decision.action == "clarify"
        assert decision.accepted is None
    else:
        assert decision.action == "get_schedule"
        assert decision.accepted == ScheduleArgs(date=expected)


def test_date_and_clock_contracts_keep_iso_formats_without_patterns():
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
    assert "pattern" not in ReminderArgs.model_json_schema()["properties"]["remind_at"]
    assert ScheduleArgs.model_json_schema()["properties"]["date"]["format"] == "date"


async def test_proposal_cannot_remove_recipient_or_change_time():
    model = AsyncMock()
    model.complete.return_value = Completion(
        '{"action":"add_reminder","arguments":{"text":"отправить отчёт",'
        '"remind_at":"2026-10-13T18:00:00+03:00"}}',
        "mock",
        50,
        25,
    )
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
    assert route.proposal.arguments["text"] == "отправить отчёт"
    assert route.issue == "grounded_correction"
    assert route.accepted.model_dump() == {
        "text": "отправить отчёт Анне",
        "remind_at": "2026-10-13T17:00:00+03:00",
    }
    messages, temperature = model.complete.call_args.args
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
