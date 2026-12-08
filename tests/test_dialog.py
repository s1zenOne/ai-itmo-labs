import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendChatAction, SendMessage
from aiogram.types import Chat, Message, Update, User

from app.config import Settings
from app.db import migrate
from app.dialog import Conversation, DialogStore, context
from app.handlers.assistant import HISTORY_CLEARED, INVALID_TEMPERATURE, assistant_router
from app.llm import Completion, ModelError
from app.prompts import PROMPTS

FAKE_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"
SETTINGS = Settings(bot_token=FAKE_TOKEN, postgres_password="test-only")
ANSWER = Completion("Ответ модели", SETTINGS.llm_model, 40, 4)


@pytest.fixture
async def telegram(pg_pool):
    await migrate(pg_pool)
    bot = Bot(FAKE_TOKEN)
    bot.session = AsyncMock()
    dispatcher = Dispatcher()
    dispatcher.include_router(assistant_router())
    llm = AsyncMock()
    llm.complete.return_value = ANSWER
    conversation = Conversation(DialogStore(pg_pool), llm, SETTINGS)
    counter = 0

    async def send(text, user=11, kind="private"):
        nonlocal counter
        counter += 1
        message = Message(
            message_id=counter,
            date=datetime.now(UTC),
            chat=Chat(id=user, type=kind),
            from_user=User(id=user, is_bot=False, first_name="Студент"),
            text=text,
        )
        await dispatcher.feed_update(
            bot, Update(update_id=counter, message=message), conversation=conversation
        )
        return [
            call.args[1]
            for call in bot.session.call_args_list
            if isinstance(call.args[1], SendMessage)
        ]

    yield send, conversation, llm, bot
    await bot.session.close()


async def test_default_prompt_and_progress(telegram):
    send, _, llm, bot = telegram
    sent = await send("Что такое список?")
    assert sent[-1].text == ANSWER.text
    llm.complete.assert_awaited_once_with(
        [
            {"role": "system", "content": PROMPTS["study"]},
            {"role": "user", "content": "Что такое список?"},
        ],
        0.7,
    )
    assert isinstance(bot.session.call_args_list[0].args[1], SendChatAction)
    await send("группа", kind="group")
    await send("/unknown")
    assert llm.complete.await_count == 1


async def test_owners_restart_and_reset(telegram, pg_pool):
    send, service, llm, _ = telegram
    await send("альфа", 11)
    await send("бета", 22)
    assert [m["content"] for m in llm.complete.call_args.args[0]][1:] == ["бета"]
    await send("/settings 0.3", 11)
    restarted = Conversation(DialogStore(pg_pool), llm, service.settings)
    await restarted.reply(11, "продолжи")
    messages, temperature = llm.complete.call_args.args
    assert [(m["role"], m["content"]) for m in messages[1:]] == [
        ("user", "альфа"),
        ("assistant", ANSWER.text),
        ("user", "продолжи"),
    ]
    assert temperature == 0.3
    assert (await send("/reset", 11))[-1].text == HISTORY_CLEARED
    assert await pg_pool.fetchval("SELECT count(*) FROM dialog_turns WHERE user_id = 11") == 0
    assert await pg_pool.fetchval("SELECT question FROM dialog_turns WHERE user_id = 22") == "бета"
    assert (await service.store.preferences(11)).temperature == 0.3
    assert (await service.store.preferences(22)).temperature == 0.7


@pytest.mark.parametrize("mode", ["translate", "quiz", "study"])
async def test_mode_clears_history_and_uses_its_prompt(telegram, pg_pool, mode):
    send, service, llm, _ = telegram
    await send("старый вопрос")
    assert (await send(f"/{mode}"))[-1].text == f"Режим /{mode} включён. {HISTORY_CLEARED}"
    assert (await service.store.preferences(11)).mode == mode
    assert await pg_pool.fetchval("SELECT count(*) FROM dialog_turns") == 0
    assert llm.complete.await_count == 1
    await send("дальше")
    assert llm.complete.call_args.args[0][0]["content"] == PROMPTS[mode]


def test_context_keeps_complete_recent_turns_and_enforces_both_limits():
    history = [("новый", "ответ"), ("я" * 1000, "старый ответ"), ("первый", None)]
    for settings in (replace(SETTINGS, context_bytes=1024), replace(SETTINGS, history_messages=2)):
        messages = context("правила", "текущий", history, settings)
        assert [(m["role"], m["content"]) for m in messages] == [
            ("system", "правила"),
            ("user", "новый"),
            ("assistant", "ответ"),
            ("user", "текущий"),
        ]
    with pytest.raises(ModelError, match="context"):
        context("правила", "ю" * 1000, [], replace(SETTINGS, context_bytes=1024))


@pytest.mark.parametrize("number", ["0.0", "0.3", "0.7", "1.0"])
async def test_settings_checks_and_applies_temperature(telegram, number):
    send, _, llm, _ = telegram
    assert (await send("/settings 0.4"))[-1].text == INVALID_TEMPERATURE
    assert (await send(f"/settings {number}"))[-1].text.endswith(f"Температура: {number}")
    llm.complete.assert_not_awaited()
    await send("вопрос")
    assert llm.complete.call_args.args[1] == float(number)


@pytest.mark.parametrize(
    ("code", "text"),
    [
        ("unavailable", "Модель сейчас недоступна. Попробуйте позже."),
        ("timeout", "Модель не успела ответить. Попробуйте ещё раз."),
        ("empty", "Модель прислала пустой ответ. Попробуйте переформулировать запрос."),
    ],
)
async def test_failed_answer_stores_only_question(telegram, pg_pool, code, text):
    send, _, llm, _ = telegram
    llm.complete.side_effect = ModelError(code)
    assert (await send("вопрос"))[-1].text == text
    assert dict(await pg_pool.fetchrow("SELECT question, answer FROM dialog_turns")) == {
        "question": "вопрос",
        "answer": None,
    }


async def test_long_telegram_answer_round_trips(telegram):
    send, _, llm, _ = telegram
    long_text = "Меня нельзя потерять 😀\n" * 500
    llm.complete.return_value = replace(ANSWER, text=long_text)
    sent = await send("длинный ответ")
    assert len(sent) > 1
    assert "".join(m.text for m in sent) == long_text
    assert all(len(m.text.encode("utf-16-le")) // 2 <= 4096 for m in sent)


@pytest.mark.parametrize("clear", ["/reset", "/translate"])
async def test_late_answer_does_not_restore_history(telegram, pg_pool, clear):
    send, service, llm, _ = telegram
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(*args):
        started.set()
        await release.wait()
        return ANSWER

    llm.complete.side_effect = slow
    task = asyncio.create_task(service.reply(11, "До очистки"))
    await started.wait()
    await send(clear)
    release.set()
    assert await task is None
    assert await pg_pool.fetchval("SELECT count(*) FROM dialog_turns") == 0
