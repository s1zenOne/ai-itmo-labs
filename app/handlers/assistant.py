from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.dialog import HISTORY_CLEARED, TEMPERATURES, Conversation

HELP = (
    "Я учебный ассистент. Отправьте вопрос или выберите режим.\n"
    "/study — объяснение по программированию\n"
    "/translate — перевод текста\n"
    "/quiz — викторина\n"
    "/settings — модель, режим и температура\n"
    "/reset — очистить историю"
)
INVALID_TEMPERATURE = "Выберите температуру: /settings 0.0, 0.3, 0.7 или 1.0."


def chunks(text: str):
    start = units = 0
    for i, character in enumerate(text):
        width = 2 if ord(character) > 0xFFFF else 1
        if units + width > 4096:
            yield text[start:i]
            start, units = i, 0
        units += width
    if start < len(text):
        yield text[start:]


def assistant_router() -> Router:
    router = Router(name="assistant")
    router.message.filter(F.chat.type == "private", F.from_user, F.text)

    @router.message(Command("start"))
    async def start(message: Message):
        await message.answer(HELP, parse_mode=None)

    @router.message(Command("study", "translate", "quiz"))
    async def mode(message: Message, command: CommandObject, conversation: Conversation):
        await conversation.store.clear(message.from_user.id, command.command)
        await message.answer(f"Режим /{command.command} включён. {HISTORY_CLEARED}")

    @router.message(Command("settings"))
    async def preferences(message: Message, command: CommandObject, conversation: Conversation):
        if command.args is not None:
            temperature = TEMPERATURES.get(command.args.strip())
            if temperature is None:
                await message.answer(INVALID_TEMPERATURE)
                return
            await conversation.store.temperature(message.from_user.id, temperature)
        settings = await conversation.store.preferences(message.from_user.id)
        await message.answer(
            f"Модель: {conversation.settings.llm_model}\n"
            f"Режим: /{settings.mode}\nТемпература: {settings.temperature:.1f}",
            parse_mode=None,
        )

    @router.message(Command("reset"))
    async def reset(message: Message, conversation: Conversation):
        await conversation.store.clear(message.from_user.id)
        await message.answer(HISTORY_CLEARED)

    @router.message(F.text.startswith("/"))
    async def unknown(message: Message):
        await message.answer("Команды перечислены в /start.")

    @router.message()
    async def dialog(message: Message, conversation: Conversation):
        if not message.text.strip():
            return
        await message.bot.send_chat_action(message.chat.id, "typing")
        reply = await conversation.reply(message.from_user.id, message.text)
        if reply is not None:
            for part in chunks(reply):
                await message.answer(part, parse_mode=None)

    return router
