from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update

from app.data_sources import SourceError, geocode
from app.handlers.tools import TOOLS_HELP, send_reply
from app.routing import tool_error
from app.tool_contracts import AmbiguousPlace, ErrorResult
from app.tool_dialog import Reply

HELP = (
    TOOLS_HELP + "\n/city — город\n/briefing_on — включить сводку\n"
    "/briefing_off — выключить сводку\n/notifications — настройки доставки\n/trace last — трасса"
)


async def private_address(handler, event: Update, data):
    message = event.message
    notification_store = data["notifications"]
    if (
        isinstance(message, Message)
        and message.chat.type == "private"
        and message.from_user
        and not message.from_user.is_bot
    ):
        await notification_store.remember_chat(message.from_user.id, message.chat.id)
    return await handler(event, data)


def notification_router() -> Router:
    router = Router(name="notifications")
    router.message.filter(F.chat.type == "private", F.from_user, F.text)

    @router.message(Command("city"))
    async def city(message: Message, command: CommandObject, conversation, http):
        owner = message.from_user.id
        store = conversation.notifications
        name = (command.args or "").strip()
        if not name:
            saved = await store.city(owner)
            if saved:
                await message.answer(f"Город: {saved.label}", parse_mode=None)
            else:
                await message.answer("Введите /city Санкт-Петербург, Россия.")
            return
        if len(name) > 100:
            await message.answer("Введите название города и регион, до 100 символов.")
            return
        try:
            result = await geocode(http, name)
        except SourceError as exc:
            await message.answer(tool_error(ErrorResult(code=exc.code)), parse_mode=None)
            return
        choices = result.places if isinstance(result, AmbiguousPlace) else [result]
        ids = await store.city_options(owner, choices, conversation.clock())
        markup = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=item.label[:100], callback_data=f"city:{id_}")]
                for id_, item in zip(ids, choices, strict=True)
            ]
        )
        await message.answer(
            "Подтвердите город по результату геокодирования.",
            reply_markup=markup,
            parse_mode=None,
        )

    @router.callback_query(F.data.startswith("city:"))
    async def city_confirmation(callback: CallbackQuery, conversation):
        message = callback.message
        if not isinstance(message, Message) or message.chat.type != "private":
            await callback.answer("Подтверждайте в личном чате.")
            return
        try:
            choice = UUID(callback.data.removeprefix("city:"))
        except ValueError:
            await callback.answer("Выбор города недоступен.")
            return
        found = await conversation.notifications.confirm_city(
            callback.from_user.id,
            choice,
            conversation.clock(),
        )
        await callback.answer()
        response = f"Город сохранён: {found.label}" if found else "Выбор города недоступен."
        await message.answer(response, parse_mode=None)

    @router.message(Command("briefing_on", "briefing_off"))
    async def briefing(message: Message, command: CommandObject, conversation):
        enabled = command.command == "briefing_on"
        valid = await conversation.notifications.set_briefing(message.from_user.id, enabled)
        if not valid:
            await message.answer("Сначала укажите /timezone и подтвердите город через /city.")
        else:
            await message.answer(
                "Ежедневная сводка включена на 08:00."
                if enabled
                else "Ежедневная сводка выключена."
            )

    @router.message(Command("notifications"))
    async def notifications(message: Message, conversation):
        settings = await conversation.notifications.get(message.from_user.id)
        city = settings.city.label if settings and settings.city else "не подтверждён"
        tz = settings.timezone if settings and settings.timezone else "не задан"
        status = "включена на 08:00" if settings and settings.briefing else "выключена"
        await message.answer(
            f"Город: {city}\nЧасовой пояс: {tz}\nЕжедневная сводка: {status}.", parse_mode=None
        )

    @router.message(Command("trace"))
    async def trace(message: Message, command: CommandObject, conversation):
        data = (command.args or "").strip()
        try:
            trace_id = None if data == "last" else UUID(data)
        except ValueError:
            await message.answer("Введите /trace last или /trace <ID>.")
            return
        text = await conversation.traces.render(message.from_user.id, trace_id)
        await send_reply(message, Reply(text))

    return router
