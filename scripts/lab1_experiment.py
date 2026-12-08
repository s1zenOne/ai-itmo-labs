"""Синтетические Telegram updates, настоящее хранилище и выбранная модель."""

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from unittest.mock import AsyncMock

from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import Chat, Message, Update, User
from aiohttp import ClientSession

from app.config import Settings
from app.db import create_pool, migrate
from app.dialog import Conversation, DialogStore
from app.handlers.assistant import HISTORY_CLEARED, assistant_router
from app.llm import Completion, Model
from app.prompts import PROMPTS

STUDENT = -10100
QUERY = (
    "Чем список отличается от кортежа в Python? Покажи объявление обоих "
    "и закончи ровно одним вопросом для самопроверки."
)
CRITERIA = [
    "Поясняет изменяемость списка и неизменяемость кортежа.",
    "Показывает синтаксис литералов списка и кортежа.",
    "Последняя строка заканчивается вопросительным знаком.",
]


@dataclass
class Sample:
    completion: Completion
    elapsed_ms: int


class MeasuredModel(Model):
    sample: Sample | None = None

    async def complete(self, messages, temperature, *, json_output=False):
        start = monotonic()
        result = await super().complete(messages, temperature, json_output=json_output)
        self.sample = Sample(result, round((monotonic() - start) * 1000))
        return result


async def run(settings: Settings, output: Path, preflight: bool) -> None:
    async with ClientSession() as session:
        model = MeasuredModel(session, settings)
        start = await model.complete([{"role": "user", "content": "Скажи «готово»."}], 0.3)
        print(f"Предварительный запрос: {start.model}, {start.completion_tokens} токенов.")
        if preflight:
            return

        pool = await create_pool(settings)
        await migrate(pool)
        bot = Bot(settings.bot_token)
        bot.session = AsyncMock()
        dispatcher = Dispatcher()
        dispatcher.include_router(assistant_router())
        service = Conversation(DialogStore(pool), model, settings)
        counter = 0

        async def send(text):
            nonlocal counter
            counter += 1
            date = datetime.now(UTC)
            message = Message(
                message_id=counter,
                date=date,
                chat=Chat(id=STUDENT, type="private"),
                from_user=User(id=STUDENT, is_bot=False, first_name="Synthetic"),
                text=text,
            )
            bot.session.reset_mock()
            await dispatcher.feed_update(
                bot,
                Update(update_id=counter, message=message),
                conversation=service,
            )
            return "".join(
                call.args[1].text
                for call in bot.session.call_args_list
                if isinstance(call.args[1], SendMessage)
            )

        try:
            runs = []
            for t in (0.0, 0.3, 0.7, 1.0):
                for _ in range(3):
                    assert await send("/reset") == HISTORY_CLEARED
                    await send(f"/settings {t:.1f}")
                    model.sample = None
                    reply = await send(QUERY)
                    if model.sample is None:
                        raise RuntimeError(f"Вызов модели завершился ошибкой: {reply}")
                    assert reply == model.sample.completion.text
                    runs.append(
                        {
                            "run": len(runs) + 1,
                            "temperature": t,
                            "characters": len(reply),
                            "ends_in_question": reply.rstrip().endswith("?"),
                            **asdict(model.sample),
                        }
                    )
                    print(f"Измерение {len(runs)}/12: T={t}, {len(reply)} символов.", flush=True)
            comparison = []
            for instruction in ("Ты учебный помощник.", PROMPTS["study"]):
                await send("/reset")
                reply = await model.complete(
                    [
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": QUERY},
                    ],
                    0.3,
                )
                comparison.append({"instruction": instruction, **asdict(reply)})
            data = {
                "date": datetime.now(UTC).isoformat(),
                "model": settings.llm_model,
                "max_tokens": settings.llm_max_tokens,
                "temperature_comparison": 0.3,
                "prompt": PROMPTS["study"],
                "query": QUERY,
                "criteria": CRITERIA,
                "runs": runs,
                "comparison": comparison,
            }
            with output.open("x", encoding="utf-8") as file:
                file.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        finally:
            await pool.execute("DELETE FROM dialog_turns WHERE user_id = $1", STUDENT)
            await pool.execute("DELETE FROM students WHERE user_id = $1", STUDENT)
            await pool.close()
            await bot.session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--output", type=Path, default=Path("docs/evaluation/lab1-run.json"))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    settings = Settings.load(args.env_file)
    settings.validate_llm()
    asyncio.run(run(settings, args.output, args.preflight))
