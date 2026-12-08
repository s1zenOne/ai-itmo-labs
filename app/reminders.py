import hashlib
import hmac
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from app.reminder_time import ParsedReminder, zone
from app.tool_contracts import ErrorResult, ReminderArgs, ReminderResult


@dataclass(frozen=True)
class Consent:
    id: UUID
    user_id: int
    task: str
    remind_at: datetime
    timezone: str
    route: str
    status: str
    approved_at: datetime | None
    expires_at: datetime

    @property
    def arguments(self) -> ReminderArgs:
        return ReminderArgs(
            text=self.task, remind_at=self.remind_at.astimezone(zone(self.timezone)).isoformat()
        )

    @classmethod
    def from_row(cls, row) -> "Consent | None":
        if row is None:
            return None
        return cls(**{name: row[name] for name in cls.__dataclass_fields__})


def signature(key: str, consent_id: UUID, owner: int) -> str:
    return hmac.new(key.encode(), f"{consent_id}:{owner}".encode(), hashlib.sha256).hexdigest()


class ReminderStore:
    def __init__(self, pool):
        self.pool = pool

    async def timezone(self, user_id: int) -> str | None:
        return await self.pool.fetchval("SELECT timezone FROM students WHERE user_id = $1", user_id)

    async def set_timezone(self, user_id: int, timezone: str) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """INSERT INTO students (user_id, timezone) VALUES ($1, $2)
                   ON CONFLICT (user_id) DO UPDATE SET timezone = EXCLUDED.timezone""",
                user_id,
                timezone,
            )
            await connection.execute("DELETE FROM reminder_drafts WHERE user_id = $1", user_id)
            await connection.execute(
                """UPDATE confirmations SET status = 'cancelled'
                   WHERE user_id = $1 AND status = 'pending' AND timezone <> $2""",
                user_id,
                timezone,
            )

    async def draft(self, user_id: int, now: datetime) -> ParsedReminder | None:
        row = await self.pool.fetchrow(
            """SELECT task, local_time FROM reminder_drafts
               WHERE user_id = $1 AND updated_at >= $2""",
            user_id,
            now - timedelta(minutes=15),
        )
        return ParsedReminder(row["task"], row["local_time"]) if row else None

    async def save_draft(self, user_id: int, parsed: ParsedReminder, now: datetime) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.fetchval(
                "SELECT user_id FROM students WHERE user_id = $1 FOR UPDATE", user_id
            )
            await connection.execute(
                """UPDATE confirmations SET status = 'cancelled'
                   WHERE user_id = $1 AND status = 'pending'""",
                user_id,
            )
            await connection.execute(
                """INSERT INTO reminder_drafts (user_id, task, local_time, updated_at)
                   VALUES ($1, $2, $3, $4) ON CONFLICT (user_id) DO UPDATE
                   SET task = EXCLUDED.task, local_time = EXCLUDED.local_time,
                       updated_at = EXCLUDED.updated_at""",
                user_id,
                parsed.task,
                parsed.remind_at,
                now,
            )

    async def by_message(self, user_id: int, message_id: int) -> Consent | None:
        return Consent.from_row(
            await self.pool.fetchrow(
                "SELECT * FROM confirmations WHERE user_id = $1 AND message_id = $2",
                user_id,
                message_id,
            )
        )

    async def prepare(
        self,
        user_id: int,
        message_id: int,
        args: ReminderArgs,
        timezone: str,
        route: str,
        now: datetime,
        *,
        source_turn_id: int | None = None,
    ) -> Consent | None:
        async with self.pool.acquire() as connection, connection.transaction():
            current_zone = await connection.fetchval(
                "SELECT timezone FROM students WHERE user_id = $1 FOR UPDATE", user_id
            )
            existing = await connection.fetchrow(
                "SELECT * FROM confirmations WHERE user_id = $1 AND message_id = $2",
                user_id,
                message_id,
            )
            if existing is not None:
                return Consent.from_row(existing)
            if current_zone != timezone or datetime.fromisoformat(args.remind_at) <= now:
                return None
            if source_turn_id is not None and not await connection.fetchval(
                "SELECT 1 FROM dialog_turns WHERE id = $1 AND user_id = $2",
                source_turn_id,
                user_id,
            ):
                return None
            await connection.execute(
                """UPDATE confirmations SET status = 'cancelled'
                   WHERE user_id = $1 AND status = 'pending'""",
                user_id,
            )
            await connection.execute("DELETE FROM reminder_drafts WHERE user_id = $1", user_id)
            return Consent.from_row(
                await connection.fetchrow(
                    """INSERT INTO confirmations
                   (id, user_id, message_id, task, remind_at, timezone, route, expires_at,
                    source_turn_id)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING *""",
                    uuid4(),
                    user_id,
                    message_id,
                    args.text,
                    datetime.fromisoformat(args.remind_at),
                    timezone,
                    route,
                    now + timedelta(minutes=5),
                    source_turn_id,
                )
            )

    async def approve(self, user_id: int, consent_id: UUID, now: datetime) -> Consent | None:
        return Consent.from_row(
            await self.pool.fetchrow(
                """UPDATE confirmations SET approved_at = COALESCE(approved_at, $3)
               WHERE user_id = $1 AND id = $2 AND
               ((status = 'pending' AND expires_at > $3 AND remind_at > $3) OR status = 'confirmed')
               RETURNING *""",
                user_id,
                consent_id,
                now,
            )
        )

    async def cancel(self, user_id: int, consent_id: UUID) -> bool:
        return bool(
            await self.pool.fetchval(
                """UPDATE confirmations SET status = 'cancelled'
               WHERE user_id = $1 AND id = $2 AND status = 'pending' RETURNING id""",
                user_id,
                consent_id,
            )
        )

    async def execute(
        self,
        owner: int,
        consent_id: UUID,
        args: ReminderArgs,
        now: datetime,
    ) -> ReminderResult | ErrorResult:
        async with self.pool.acquire() as connection, connection.transaction():
            consent = Consent.from_row(
                await connection.fetchrow(
                    "SELECT * FROM confirmations WHERE user_id = $1 AND id = $2 FOR UPDATE",
                    owner,
                    consent_id,
                )
            )
            if (
                consent is None
                or consent.approved_at is None
                or consent.arguments != args
                or consent.route != "schedule"
            ):
                return ErrorResult(code="forbidden")
            if consent.status == "cancelled":
                return ErrorResult(code="cancelled")
            inserted = False
            if consent.status != "confirmed":
                if consent.expires_at <= now or consent.approved_at >= consent.expires_at:
                    return ErrorResult(code="expired")
                if consent.remind_at <= now:
                    return ErrorResult(code="past")
                await connection.execute(
                    "INSERT INTO reminders VALUES ($1, $2, $3, $4, $5)",
                    consent.id,
                    owner,
                    consent.task,
                    consent.remind_at,
                    consent.timezone,
                )
                await connection.execute(
                    "UPDATE confirmations SET status = 'confirmed' WHERE id = $1", consent.id
                )
                inserted = True
            return ReminderResult(
                id=str(consent.id),
                remind_at=consent.remind_at.astimezone(zone(consent.timezone)),
                timezone=consent.timezone,
                created=inserted,
            )
