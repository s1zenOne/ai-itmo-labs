import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from aiogram.exceptions import TelegramForbiddenError, TelegramNetworkError
from aiogram.methods import SendMessage

from app.db import migrate
from app.notifications import Briefing, NotificationStore, NotificationWorker
from app.reminders import ReminderStore
from app.tool_contracts import (
    ErrorResult,
    Place,
    ReminderArgs,
    ScheduleResult,
    WeatherAtArgs,
    WeatherResult,
)

NOW = datetime.fromisoformat("2026-12-09T08:03:00+03:00")
ZONE = "Europe/Moscow"
CITY = Place(
    name="Санкт-Петербург",
    country="Россия",
    region="Санкт-Петербург",
    latitude=59.9386,
    longitude=30.3141,
)
METHOD = SendMessage(chat_id=801, text="Проверка")
TASK = "вернуть учебную книгу"


class Clock:
    def __init__(self, value=NOW):
        self.value = value

    def __call__(self):
        return self.value


@pytest.fixture
async def deliveries(pg_pool):
    await migrate(pg_pool)
    storage = NotificationStore(pg_pool)
    await storage.remember_chat(11, 801)
    await ReminderStore(pg_pool).set_timezone(11, ZONE)
    return storage


async def reminder(pool, due, user=11, message=1):
    store = ReminderStore(pool)
    args = ReminderArgs(text=TASK, remind_at=due.isoformat())
    created = due - timedelta(minutes=3)
    confirmation = await store.prepare(user, message, args, ZONE, "schedule", created)
    assert await store.approve(user, confirmation.id, created)
    result = await store.execute(user, confirmation.id, args, created)
    return result.id


async def opt_in(store):
    choices = await store.city_options(11, [CITY], NOW)
    assert await store.confirm_city(12, choices[0], NOW) is None
    assert (await store.confirm_city(11, choices[0], NOW)).label == "Санкт-Петербург, Россия"
    assert await store.set_briefing(11, True)


async def test_two_preparations_and_two_workers_use_one_job_and_trusted_address(
    deliveries, pg_pool
):
    await reminder(pg_pool, NOW - timedelta(seconds=5))
    await deliveries.prepare(NOW)
    await deliveries.prepare(NOW)
    await asyncio.gather(deliveries.prepare(NOW), deliveries.prepare(NOW))
    assert await pg_pool.fetchval("SELECT count(*) FROM notifications") == 1
    bot = AsyncMock()
    workers = [NotificationWorker(deliveries, AsyncMock(), bot, clock=Clock()) for _ in range(2)]
    await asyncio.gather(*(worker.tick() for worker in workers))
    bot.send_message.assert_awaited_once_with(
        801,
        "Напоминание (с опозданием)\nвернуть учебную книгу\n08:02:55 (Europe/Moscow)",
        parse_mode=None,
    )
    row = await pg_pool.fetchrow("SELECT status, attempts, sent_at FROM notifications")
    assert tuple(row.values()) == ("sent", 1, NOW)


@pytest.mark.parametrize(
    ("delta", "state"),
    [
        (timedelta(seconds=-1), "pending"),
        (timedelta(0), "sent"),
        (timedelta(minutes=15), "sent"),
        (timedelta(minutes=15, seconds=1), "missed"),
    ],
)
async def test_reminder_lateness(deliveries, pg_pool, delta, state):
    await reminder(pg_pool, NOW - delta)
    bot = AsyncMock()
    await NotificationWorker(deliveries, AsyncMock(), bot, clock=Clock()).tick()
    assert await pg_pool.fetchval("SELECT status FROM notifications") == state
    assert bot.send_message.await_count == int(state == "sent")


async def test_restart_expired_lease_and_three_temporary_attempts(deliveries, pg_pool):
    await reminder(pg_pool, NOW)
    await deliveries.prepare(NOW)
    abandoned = await deliveries.claim(NOW)
    assert abandoned.attempts == 1
    assert await deliveries.claim(NOW + timedelta(seconds=89)) is None
    clock = Clock(NOW + timedelta(seconds=90))
    bot = AsyncMock()
    bot.send_message.side_effect = TelegramNetworkError(method=METHOD, message="test transient")
    restarted = NotificationWorker(deliveries, AsyncMock(), bot, clock=clock)
    await restarted.tick()
    assert (await pg_pool.fetchrow("SELECT attempts, status FROM notifications"))["attempts"] == 2
    clock.value += timedelta(seconds=20)
    await restarted.tick()
    clock.value += timedelta(seconds=30)
    await restarted.tick()
    assert tuple(
        (await pg_pool.fetchrow("SELECT attempts, status, error_code FROM notifications")).values()
    ) == (3, "failed", "temporary")
    assert bot.send_message.await_count == 2


async def test_stage_two_rows_survive_upgrade_and_enter_queue(pg_pool):
    await migrate(pg_pool, through="002_tools.sql")
    await pg_pool.execute(
        "INSERT INTO students (user_id, mode, temperature) VALUES (11, 'quiz', 0.3)"
    )
    confirmation = await pg_pool.fetchval(
        """INSERT INTO confirmations (
               id, user_id, message_id, task, remind_at, timezone, route,
               expires_at, approved_at, status
           ) VALUES (
               gen_random_uuid(), 11, 1, $1, $2, $3, 'schedule',
               $2::timestamptz - interval '1 minute',
               $2::timestamptz - interval '2 minutes', 'confirmed'
           ) RETURNING id""",
        TASK,
        NOW,
        ZONE,
    )
    await pg_pool.execute(
        "INSERT INTO reminders VALUES ($1, 11, $2, $3, $4)", confirmation, TASK, NOW, ZONE
    )
    await migrate(pg_pool)
    storage = NotificationStore(pg_pool)
    await storage.remember_chat(11, 801)
    await storage.prepare(NOW)
    job = await storage.claim(NOW)
    assert job.reminder_id == confirmation
    assert (await pg_pool.fetchrow("SELECT mode, temperature FROM students WHERE user_id = 11"))[
        "mode"
    ] == "quiz"


async def test_permanent_error_is_terminal(deliveries, pg_pool):
    await reminder(pg_pool, NOW)
    bot = AsyncMock()
    bot.send_message.side_effect = TelegramForbiddenError(method=METHOD, message="test blocked")
    worker = NotificationWorker(deliveries, AsyncMock(), bot, clock=Clock())
    await worker.tick()
    await worker.tick()
    assert tuple(
        (await pg_pool.fetchrow("SELECT attempts, status, error_code FROM notifications")).values()
    ) == (1, "failed", "permanent")
    assert bot.send_message.await_count == 1


@pytest.mark.parametrize(
    ("hour", "minute", "second", "sends"),
    [
        (7, 59, 59, 0),
        (8, 0, 0, 1),
        (9, 0, 0, 1),
        (9, 0, 1, 0),
    ],
)
async def test_briefing_local_window_and_daily_key(
    deliveries, pg_pool, hour, minute, second, sends
):
    assert not await deliveries.set_briefing(11, True)
    await opt_in(deliveries)
    bot, briefing = AsyncMock(), AsyncMock()
    briefing.compose.return_value = "Сводка с источником."
    clock = Clock(NOW.replace(hour=hour, minute=minute, second=second))
    worker = NotificationWorker(deliveries, briefing, bot, clock=clock)
    await asyncio.gather(deliveries.prepare(clock()), deliveries.prepare(clock()))
    await worker.tick()
    await worker.tick()
    assert bot.send_message.await_count == sends
    assert await pg_pool.fetchval("SELECT count(*) FROM notifications") == sends
    if sends:
        assert bot.send_message.await_args.args[0] == 801
        event_key = await pg_pool.fetchval("SELECT event_key FROM notifications")
        assert event_key == "briefing:11:2026-12-09"


async def test_slow_mcp_does_not_lock_settings_and_consent_is_rechecked(deliveries, pg_pool):
    await opt_in(deliveries)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def slow(*args):
        entered.set()
        await finish.wait()
        return "Тестовая сводка"

    briefing, bot = AsyncMock(), AsyncMock()
    briefing.compose.side_effect = slow
    worker = NotificationWorker(deliveries, briefing, bot, clock=Clock())
    task = asyncio.create_task(worker.tick())
    await entered.wait()
    async with asyncio.timeout(1):
        await ReminderStore(pg_pool).set_timezone(11, "Europe/Paris")
        await deliveries.set_briefing(11, False)
    finish.set()
    await task
    bot.send_message.assert_not_awaited()
    assert await pg_pool.fetchval("SELECT status FROM notifications") == "cancelled"


async def test_slow_telegram_does_not_lock_settings(deliveries, pg_pool):
    await reminder(pg_pool, NOW)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def slow(*args, **kwargs):
        entered.set()
        await finish.wait()

    bot = AsyncMock()
    bot.send_message.side_effect = slow
    worker = NotificationWorker(deliveries, AsyncMock(), bot, clock=Clock())
    task = asyncio.create_task(worker.tick())
    await entered.wait()
    async with asyncio.timeout(1):
        await ReminderStore(pg_pool).set_timezone(11, "Europe/Paris")
        await deliveries.set_briefing(11, False)
    finish.set()
    await task
    assert await pg_pool.fetchval("SELECT status FROM notifications") == "sent"


async def test_briefing_uses_confirmed_moscow_and_keeps_delivery_timezone(deliveries, pg_pool):
    now = datetime.fromisoformat("2026-12-09T08:37:36-08:00")
    delivery_zone = "America/Los_Angeles"
    await ReminderStore(pg_pool).set_timezone(11, delivery_zone)
    moscow = Place(
        name="Москва",
        country="Россия",
        region="Москва",
        latitude=55.75204,
        longitude=37.61781,
    )
    other = moscow.model_copy(
        update={"region": "Тверская Область", "latitude": 56.91775, "longitude": 32.16579}
    )
    _, choice = await deliveries.city_options(11, [other, moscow], now)
    assert await deliveries.confirm_city(11, choice, now) == moscow
    assert await deliveries.set_briefing(11, True)

    async def load(name, args, allowed):
        if name == "get_weather_at":
            assert name in allowed
            assert args == WeatherAtArgs(place=moscow)
            return WeatherResult(
                place=args.place,
                temperature_c=-2,
                weather_code=73,
                wind_kmh=10.1,
                observed_at="2026-12-09T19:30",
                timezone=ZONE,
            )
        assert name == "get_schedule"
        return ScheduleResult(date=args.date, timezone=ZONE, lessons=[])

    tools, bot = AsyncMock(), AsyncMock()
    tools.resource.return_value = ErrorResult(code="unavailable")
    tools.call.side_effect = load
    worker = NotificationWorker(deliveries, Briefing(deliveries, tools), bot, clock=Clock(now))
    await worker.tick()
    await worker.tick()

    bot.send_message.assert_awaited_once()
    _, text = bot.send_message.await_args.args
    assert "Погода: Москва, Россия · -2 °C, ветер 10.1 км/ч." in text
    assert "Какой город" not in text
    assert "Подготовлено 09.12.2026 08:37:36 (America/Los_Angeles)." in text
    assert await pg_pool.fetchval("SELECT status FROM notifications") == "sent"


async def test_briefing_keeps_available_sections_and_reports_missing_sources(deliveries):
    await opt_in(deliveries)
    await deliveries.prepare(NOW)
    job = await deliveries.claim(NOW)
    tools = AsyncMock()

    async def load(name, args, allowed):
        assert "add_reminder" not in allowed
        if name == "get_schedule":
            return ScheduleResult(date=args.date, timezone=ZONE, lessons=[])
        return ErrorResult(code="timeout")

    tools.call.side_effect = load
    tools.resource.return_value = ErrorResult(code="unavailable")
    text = await Briefing(deliveries, tools).compose(job, await deliveries.get(11), NOW)
    assert "занятий нет" in text
    assert "Напоминания: нет." in text
    assert "Сервис не успел ответить" in text
    assert "каталог материалов недоступен" in text
    assert "Подготовлено 09.12.2026 08:03:00 (Europe/Moscow)" in text
