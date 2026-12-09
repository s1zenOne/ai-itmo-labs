import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from uuid import UUID, uuid4

from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
    TelegramUnauthorizedError,
)

from app.dialog import ensure_student
from app.handlers.assistant import chunks
from app.materials import CATALOG, Catalog, MaterialsResult, SearchArgs
from app.reminder_time import zone
from app.tool_contracts import Place, ScheduleArgs, WeatherAtArgs, WeatherResult
from app.tool_dialog import render
from app.traces import Trace, TraceStore, record_trace, span

logger = logging.getLogger(__name__)

LEASE = timedelta(seconds=90)
BRIEFING_OPERATIONS = {"get_schedule", "get_weather_at", "search_materials"}


@dataclass(frozen=True)
class Delivery:
    user_id: int
    chat_id: int
    timezone: str | None
    city: Place | None
    briefing: bool
    revision: int


@dataclass(frozen=True)
class Job:
    id: UUID
    user_id: int
    kind: str
    timezone: str
    reminder_id: UUID | None
    local_date: date | None
    consent_revision: int | None
    due_at: datetime
    expires_at: datetime
    attempts: int
    claim_id: UUID

    @classmethod
    def from_row(cls, row) -> "Job | None":
        return cls(**{name: row[name] for name in cls.__dataclass_fields__}) if row else None


class NotificationStore:
    def __init__(self, pool):
        self.pool = pool

    async def remember_chat(self, user_id: int, chat_id: int):
        async with self.pool.acquire() as connection, connection.transaction():
            await ensure_student(connection, user_id)
            await connection.execute(
                """INSERT INTO delivery_preferences (user_id, chat_id) VALUES ($1, $2)
                   ON CONFLICT (user_id) DO UPDATE SET chat_id = EXCLUDED.chat_id
                   WHERE delivery_preferences.chat_id <> EXCLUDED.chat_id""",
                user_id,
                chat_id,
            )

    async def get(self, user_id: int) -> Delivery | None:
        row = await self.pool.fetchrow(
            """SELECT d.*, s.timezone FROM delivery_preferences d
               JOIN students s USING (user_id) WHERE d.user_id = $1""",
            user_id,
        )
        if row is None:
            return None
        return Delivery(
            row["user_id"],
            row["chat_id"],
            row["timezone"],
            Place.model_validate_json(row["city"]) if row["city"] else None,
            row["briefing"],
            row["revision"],
        )

    async def city(self, user_id: int) -> Place | None:
        settings = await self.get(user_id)
        return settings.city if settings else None

    async def city_options(self, user_id: int, cities: list[Place], now: datetime) -> list[UUID]:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.fetchval(
                "SELECT user_id FROM delivery_preferences WHERE user_id = $1 FOR UPDATE",
                user_id,
            )
            await connection.execute("DELETE FROM city_choices WHERE user_id = $1", user_id)
            ids = [uuid4() for _ in cities]
            await connection.executemany(
                "INSERT INTO city_choices VALUES ($1, $2, $3, $4)",
                [
                    (id_, user_id, city.model_dump_json(), now + timedelta(minutes=5))
                    for id_, city in zip(ids, cities, strict=True)
                ],
            )
        return ids

    async def confirm_city(self, user_id: int, choice: UUID, now: datetime) -> Place | None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.fetchval(
                "SELECT user_id FROM delivery_preferences WHERE user_id = $1 FOR UPDATE",
                user_id,
            )
            city = await connection.fetchval(
                """SELECT city FROM city_choices WHERE id = $1 AND user_id = $2
                   AND expires_at > $3""",
                choice,
                user_id,
                now,
            )
            if city is None:
                return None
            await connection.execute(
                """UPDATE delivery_preferences SET city = $2, revision = revision + 1
                   WHERE user_id = $1""",
                user_id,
                city,
            )
            await connection.execute("DELETE FROM city_choices WHERE user_id = $1", user_id)
            return Place.model_validate_json(city)

    async def set_briefing(self, user_id: int, enabled: bool) -> bool:
        return bool(
            await self.pool.fetchval(
                """UPDATE delivery_preferences d SET briefing = $2,
               revision = revision + CASE WHEN briefing IS DISTINCT FROM $2 THEN 1 ELSE 0 END
               FROM students s WHERE d.user_id = $1 AND s.user_id = d.user_id
                 AND (NOT $2 OR (d.city IS NOT NULL AND s.timezone IS NOT NULL))
               RETURNING d.user_id""",
                user_id,
                enabled,
            )
        )

    async def prepare(self, now: datetime) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """INSERT INTO notifications (
                       event_key, user_id, kind, reminder_id, timezone,
                       due_at, expires_at, available_at
                   )
                   SELECT 'reminder:' || id, user_id, 'reminder', id, timezone, remind_at,
                          remind_at + interval '15 minutes', remind_at FROM reminders
                   WHERE NOT EXISTS (
                     SELECT 1 FROM notifications n WHERE n.event_key = 'reminder:' || reminders.id
                   )
                   ORDER BY id ON CONFLICT (event_key) DO NOTHING"""
            )
            await connection.execute(
                """WITH settings AS (
                     SELECT s.user_id, s.timezone, d.revision,
                            ($1::timestamptz AT TIME ZONE s.timezone)::date AS local_date
                     FROM students s JOIN delivery_preferences d USING (user_id)
                     WHERE d.briefing AND d.city IS NOT NULL AND s.timezone IS NOT NULL
                   ), due AS (
                     SELECT *, (local_date + time '08:00') AT TIME ZONE timezone AS instant
                     FROM settings
                   )
                   INSERT INTO notifications (
                       event_key, user_id, kind, local_date, timezone, consent_revision,
                       due_at, expires_at, available_at
                   )
                   SELECT 'briefing:' || user_id || ':' || local_date, user_id,
                          'briefing', local_date, timezone, revision, instant,
                          instant + interval '60 minutes', instant
                   FROM due WHERE $1 BETWEEN instant AND instant + interval '60 minutes'
                   ORDER BY user_id
                   ON CONFLICT (event_key) DO NOTHING""",
                now,
            )

    async def claim(self, now: datetime) -> Job | None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """UPDATE notifications SET status = CASE WHEN expires_at < $1
                       THEN 'missed' ELSE 'failed' END,
                       error_code = CASE WHEN expires_at < $1 THEN 'late' ELSE 'attempts' END,
                       lease_until = NULL, claim_id = NULL
                   WHERE (status = 'pending' OR (status = 'claimed' AND lease_until <= $1))
                     AND (expires_at < $1 OR attempts >= 3)""",
                now,
            )
            row = await connection.fetchrow(
                """WITH next AS (
                     SELECT id FROM notifications
                     WHERE (status = 'pending' OR (status = 'claimed' AND lease_until <= $1))
                       AND available_at <= $1 AND expires_at >= $1 AND attempts < 3
                     ORDER BY due_at, id FOR UPDATE SKIP LOCKED LIMIT 1
                   )
                   UPDATE notifications n SET status = 'claimed', claim_id = $2,
                       lease_until = $3, attempts = attempts + 1
                   FROM next WHERE n.id = next.id RETURNING n.*""",
                now,
                uuid4(),
                now + LEASE,
            )
            return Job.from_row(row)

    async def complete(self, job: Job, status: str, now: datetime, code=None, retry_after=0):
        available = now + timedelta(seconds=retry_after)
        if status == "pending" and (job.attempts >= 3 or available > job.expires_at):
            status = "failed" if job.attempts >= 3 else "missed"
        await self.pool.execute(
            """UPDATE notifications SET status = $3, available_at = $4,
                   lease_until = NULL, claim_id = NULL, error_code = $5,
                   sent_at = CASE WHEN $3 = 'sent' THEN $6 ELSE sent_at END
               WHERE id = $1 AND claim_id = $2 AND status = 'claimed'""",
            job.id,
            job.claim_id,
            status,
            available,
            code,
            now,
        )

    async def owns_claim(self, job: Job, now: datetime) -> bool:
        return bool(
            await self.pool.fetchval(
                """SELECT 1 FROM notifications WHERE id = $1 AND claim_id = $2
               AND status = 'claimed' AND lease_until > $3""",
                job.id,
                job.claim_id,
                now,
            )
        )

    async def today_reminders(self, user_id: int, local_date: date, tz: str):
        return await self.pool.fetch(
            """SELECT task, remind_at FROM reminders WHERE user_id = $1
               AND (remind_at AT TIME ZONE $3)::date = $2 ORDER BY remind_at LIMIT 6""",
            user_id,
            local_date,
            tz,
        )


def briefing_allowed(delivery: Delivery | None, job: Job) -> bool:
    return bool(
        delivery
        and delivery.briefing
        and delivery.city
        and delivery.timezone == job.timezone
        and delivery.revision == job.consent_revision
    )


class Briefing:
    def __init__(self, store, tools):
        self.store = store
        self.tools = tools

    async def advice(self):
        catalog = await self.tools.resource(CATALOG, {CATALOG})
        if not isinstance(catalog, Catalog):
            return "Учебный совет: каталог материалов недоступен."
        result = await self.tools.call(
            "search_materials",
            SearchArgs(query="учебная самопроверка"),
            BRIEFING_OPERATIONS,
        )
        if not isinstance(result, MaterialsResult):
            return "Учебный совет: поиск материалов недоступен."
        for source in result.matches:
            if source.id == "study-tip" and any(item.id == source.id for item in catalog.entries):
                return f"Учебный совет: {source.fact}\nИсточник: {source.url}"
        return "Учебный совет: подходящий материал не найден."

    async def compose(self, job: Job, delivery: Delivery, now: datetime) -> str:
        await self.tools.refresh()
        schedule, weather, reminders, advice = await asyncio.gather(
            self.tools.call(
                "get_schedule",
                ScheduleArgs(date=job.local_date.isoformat()),
                BRIEFING_OPERATIONS,
            ),
            self.tools.call(
                "get_weather_at",
                WeatherAtArgs(place=delivery.city),
                BRIEFING_OPERATIONS,
            ),
            self.store.today_reminders(job.user_id, job.local_date, job.timezone),
            self.advice(),
        )
        local = now.astimezone(zone(job.timezone))
        schedule_line = f"Занятия: {render(schedule)}"
        if isinstance(weather, WeatherResult):
            weather_line = (
                f"Погода: {weather.place.label} · {weather.temperature_c:g} °C, "
                f"ветер {weather.wind_kmh:g} км/ч."
            )
        else:
            weather_line = f"Погода: {render(weather)}"
        reminder_lines = [
            f"{row['remind_at'].astimezone(zone(job.timezone)):%H:%M} · {row['task']}"
            for row in reminders[:4]
        ]
        if len(reminders) > 4:
            reminder_lines.append("Есть и другие напоминания на сегодня.")
        reminder_line = "Напоминания: " + ("\n".join(reminder_lines) if reminders else "нет.")
        parts = [
            f"Утренняя сводка · {job.local_date.isoformat()}",
            schedule_line[:600],
            reminder_line[:1200],
            weather_line[:500],
            advice[:650],
            f"Подготовлено {local:%d.%m.%Y %H:%M:%S} ({job.timezone}).",
        ]
        return next(chunks("\n\n".join(parts)))


class NotificationWorker:
    def __init__(self, store, briefing, bot, *, clock=lambda: datetime.now(UTC), interval=5):
        self.store = store
        self.briefing = briefing
        self.bot = bot
        self.clock = clock
        self.interval = interval
        self.traces = TraceStore(store.pool)

    async def tick(self):
        await self.store.prepare(self.clock())
        for _ in range(8):
            job = await self.store.claim(self.clock())
            if job is None:
                return
            trace = Trace(job.user_id, job.kind, self.clock())
            with record_trace(trace):
                await self.deliver(job)
            await self.traces.save(trace)

    async def run(self):
        while True:
            try:
                await self.tick()
            except Exception:
                logger.warning("notifications.tick result=error")
            await asyncio.sleep(self.interval)

    async def deliver(self, job: Job):
        start = self.clock()
        delivery = await self.store.get(job.user_id)
        if job.kind == "briefing" and not briefing_allowed(delivery, job):
            await self.store.complete(job, "cancelled", start, "consent_changed")
            return
        try:
            if job.kind == "briefing":
                with span("briefing", "prepare"):
                    async with asyncio.timeout(30):
                        message = await self.briefing.compose(job, delivery, start)
            else:
                task = await self.store.pool.fetchval(
                    "SELECT task FROM reminders WHERE id = $1 AND user_id = $2",
                    job.reminder_id,
                    job.user_id,
                )
                if task is None:
                    await self.store.complete(job, "failed", start, "reminder_missing")
                    return
                when = job.due_at.astimezone(zone(job.timezone))
                late = " (с опозданием)" if start > job.due_at else ""
                message = f"Напоминание{late}\n{task}\n{when:%H:%M:%S} ({job.timezone})"
            now = self.clock()
            if now > job.expires_at:
                await self.store.complete(job, "missed", now, "late")
                return
            if not await self.store.owns_claim(job, now):
                return
            # Re-read trusted routing and consent after MCP, before the send.
            delivery = await self.store.get(job.user_id)
            if job.kind == "briefing" and not briefing_allowed(delivery, job):
                await self.store.complete(job, "cancelled", now, "consent_changed")
                return
            if delivery is None:
                await self.store.complete(job, "pending", now, "chat_missing", 30)
                return
            with span("telegram", "send"):
                async with asyncio.timeout(35):
                    await self.bot.send_message(delivery.chat_id, message, parse_mode=None)
        except TelegramRetryAfter as exc:
            await self.store.complete(job, "pending", self.clock(), "rate_limit", exc.retry_after)
        except (TelegramNetworkError, TelegramServerError, TimeoutError):
            await self.store.complete(job, "pending", self.clock(), "temporary", 10 * job.attempts)
        except (TelegramBadRequest, TelegramForbiddenError, TelegramUnauthorizedError):
            await self.store.complete(job, "failed", self.clock(), "permanent")
        else:
            await self.store.complete(job, "sent", self.clock())
