from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.handlers.assistant import HELP, chunks
from app.reminder_time import zone
from app.tool_dialog import Reply, ToolConversation

TOOLS_HELP = HELP + "\n/tools — инструменты\n/timezone — часовой пояс\n/why — решение агента"


async def send_reply(message: Message, reply: Reply):
    markup = None
    if reply.confirmation:
        markup = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Подтвердить", callback_data=f"yes:{reply.confirmation}"
                    ),
                    InlineKeyboardButton(text="Отменить", callback_data=f"no:{reply.confirmation}"),
                ]
            ]
        )
    for part in chunks(reply.text):
        await message.answer(part, parse_mode=None, reply_markup=markup)


def tools_router(help_text: str = TOOLS_HELP) -> Router:
    router = Router(name="tools")
    router.message.filter(F.chat.type == "private", F.from_user, F.text)

    @router.message(Command("start"))
    async def start(message: Message):
        await message.answer(help_text, parse_mode=None)

    @router.message(Command("tools"))
    async def show_tools(message: Message, conversation: ToolConversation):
        await conversation.tools.refresh()
        names = sorted(conversation.tools.tools)
        resources = sorted(conversation.tools.resources)
        text = "\n".join([*names, *resources]) if names or resources else "MCP сейчас недоступен."
        await message.answer(text, parse_mode=None)

    @router.message(Command("timezone"))
    async def set_timezone(
        message: Message,
        command: CommandObject,
        conversation: ToolConversation,
    ):
        owner = message.from_user.id
        if not command.args:
            current = await conversation.reminders.timezone(owner)
            text = f"Часовой пояс: {current}" if current else "Часовой пояс пока не задан."
            await message.answer(text + "\nВведите /timezone Europe/Moscow.")
            return
        try:
            name = zone(command.args.strip()).key
        except ValueError:
            await message.answer("Зона не найдена. Пример: /timezone Europe/Moscow.")
            return
        await conversation.reminders.set_timezone(owner, name)
        await message.answer(f"Часовой пояс: {name}")

    @router.message(Command("why"))
    async def why(message: Message, conversation: ToolConversation):
        await message.answer(
            await conversation.last_decision(message.from_user.id), parse_mode=None
        )

    @router.callback_query(F.data.startswith("yes:") | F.data.startswith("no:"))
    async def confirm(callback: CallbackQuery, conversation: ToolConversation):
        message = callback.message
        if not isinstance(message, Message) or message.chat.type != "private":
            await callback.answer("Подтверждайте в личном чате.")
            return
        decision, raw = callback.data.split(":", 1)
        try:
            action_id = UUID(raw)
        except ValueError:
            await callback.answer("Это подтверждение недоступно.")
            return
        owner = callback.from_user.id
        await callback.answer()
        if decision == "no":
            ok = await conversation.reminders.cancel(owner, action_id)
            response = Reply("Напоминание отменено." if ok else "Это подтверждение недоступно.")
        else:
            response = await conversation.confirm(owner, action_id)
        await send_reply(message, response)

    @router.message(~F.text.startswith("/"))
    async def receive(message: Message, conversation: ToolConversation):
        if not message.text.strip():
            return
        await message.bot.send_chat_action(message.chat.id, "typing")
        reply = await conversation.receive(
            message.from_user.id,
            message.text,
            message.message_id,
        )
        if reply is not None:
            await send_reply(message, reply)

    return router
