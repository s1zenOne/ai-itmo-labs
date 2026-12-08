from asyncio import Lock
from dataclasses import dataclass
from weakref import WeakValueDictionary

import asyncpg

from app.config import Settings
from app.llm import ERRORS, UNAVAILABLE, Message, Model, ModelError
from app.prompts import PROMPTS

TEMPERATURES = {"0.0": 0.0, "0.3": 0.3, "0.7": 0.7, "1.0": 1.0}
HISTORY_CLEARED = "История очищена."


@dataclass(frozen=True)
class Preferences:
    mode: str
    temperature: float


@dataclass(frozen=True)
class Turn:
    id: int
    preferences: Preferences
    history: list[tuple[str, str | None]]


async def ensure_student(connection, user_id: int) -> None:
    await connection.execute(
        "INSERT INTO students (user_id) VALUES ($1) ON CONFLICT DO NOTHING", user_id
    )


class DialogStore:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def preferences(self, user_id: int) -> Preferences:
        await ensure_student(self.pool, user_id)
        row = await self.pool.fetchrow(
            "SELECT mode, temperature FROM students WHERE user_id = $1", user_id
        )
        return Preferences(row["mode"], float(row["temperature"]))

    async def temperature(self, user_id: int, value: float) -> None:
        await self.pool.execute(
            """INSERT INTO students (user_id, temperature) VALUES ($1, $2)
               ON CONFLICT (user_id) DO UPDATE SET temperature = EXCLUDED.temperature""",
            user_id,
            value,
        )

    async def clear(self, user_id: int, mode: str | None = None) -> None:
        async with self.pool.acquire() as connection, connection.transaction():
            await ensure_student(connection, user_id)
            await connection.execute(
                "UPDATE students SET mode = COALESCE($2, mode) WHERE user_id = $1", user_id, mode
            )
            await connection.execute("DELETE FROM dialog_turns WHERE user_id = $1", user_id)
            await connection.execute("DELETE FROM reminder_drafts WHERE user_id = $1", user_id)
            await connection.execute(
                """UPDATE confirmations SET status = 'cancelled'
                   WHERE user_id = $1 AND status = 'pending'""",
                user_id,
            )

    async def begin(self, user_id: int, text: str, limit: int) -> Turn:
        async with self.pool.acquire() as connection, connection.transaction():
            await ensure_student(connection, user_id)
            row = await connection.fetchrow(
                "SELECT mode, temperature FROM students WHERE user_id = $1 FOR UPDATE", user_id
            )
            history = await connection.fetch(
                """SELECT question, answer FROM dialog_turns
                   WHERE user_id = $1 ORDER BY id DESC LIMIT $2""",
                user_id,
                limit,
            )
            turn_id = await connection.fetchval(
                "INSERT INTO dialog_turns (user_id, question) VALUES ($1, $2) RETURNING id",
                user_id,
                text,
            )
        return Turn(
            turn_id,
            Preferences(row["mode"], float(row["temperature"])),
            [(item["question"], item["answer"]) for item in history],
        )

    async def finish(self, user_id: int, turn_id: int, answer: str) -> bool:
        return bool(
            await self.pool.fetchval(
                """UPDATE dialog_turns SET answer = $3
               WHERE user_id = $1 AND id = $2 AND answer IS NULL RETURNING id""",
                user_id,
                turn_id,
                answer,
            )
        )


def message_size(message: Message) -> int:
    return len(message["content"].encode("utf-8")) + 16


def context(
    instruction: str,
    text: str,
    history: list[tuple[str, str | None]],
    settings: Settings,
) -> list[Message]:
    system: Message = {"role": "system", "content": instruction}
    current: Message = {"role": "user", "content": text}
    remaining = settings.context_bytes - message_size(system) - message_size(current)
    if remaining < 0:
        raise ModelError("context")
    selected = []
    count = 0
    for question, answer in history:
        pair: list[Message] = [{"role": "user", "content": question}]
        if answer is not None:
            pair.append({"role": "assistant", "content": answer})
        size = sum(map(message_size, pair))
        if count + len(pair) > settings.history_messages or size > remaining:
            break
        selected.append(pair)
        count += len(pair)
        remaining -= size
    return [system, *(entry for pair in reversed(selected) for entry in pair), current]


class Conversation:
    def __init__(self, store: DialogStore, model: Model, settings: Settings):
        self.store = store
        self.model = model
        self.settings = settings
        self.locks: WeakValueDictionary[int, Lock] = WeakValueDictionary()

    def user_lock(self, user_id: int) -> Lock:
        return self.locks.setdefault(user_id, Lock())

    async def reply(self, user_id: int, text: str) -> str | None:
        async with self.user_lock(user_id):
            turn = await self.store.begin(user_id, text, self.settings.history_messages)
            preferences = turn.preferences
            try:
                messages = context(PROMPTS[preferences.mode], text, turn.history, self.settings)
                completion = await self.model.complete(messages, preferences.temperature)
            except ModelError as exc:
                return ERRORS.get(exc.code, UNAVAILABLE)
            if await self.store.finish(user_id, turn.id, completion.text):
                return completion.text
        return None
