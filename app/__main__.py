import argparse
import asyncio
import logging
from contextlib import AsyncExitStack

from aiogram import Dispatcher
from aiohttp import ClientSession

from app.config import ConfigError, Settings
from app.db import create_pool, migrate
from app.dialog import DialogStore
from app.handlers.assistant import assistant_router
from app.handlers.notifications import HELP, notification_router, private_address
from app.handlers.tools import tools_router
from app.health import HealthState, start_health_server
from app.llm import Model
from app.logging_setup import configure_logging
from app.mcp_client import connect_tools
from app.notifications import Briefing, NotificationStore, NotificationWorker
from app.specialists import SpecializedConversation
from app.telegram import create_bot

logger = logging.getLogger("app")


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    runner = None
    resources = AsyncExitStack()
    worker_task = None
    try:
        state.pool = await create_pool(settings)
        logger.info("PostgreSQL подключён: SELECT 1 выполнен.")
        # Начальная проверка токена и маршрута через прокси ограничена по времени.
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()
        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )
        logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)
        await migrate(state.pool)
        session = await resources.enter_async_context(ClientSession())
        tools = await resources.enter_async_context(connect_tools(settings))
        notification_store = NotificationStore(state.pool)
        conversation = SpecializedConversation(
            DialogStore(state.pool),
            Model(session, settings),
            settings,
            tools,
            notifications=notification_store,
        )
        worker = NotificationWorker(
            notification_store,
            Briefing(notification_store, tools),
            bot,
            interval=settings.notification_interval,
        )
        dispatcher = Dispatcher()
        dispatcher.update.outer_middleware(private_address)
        dispatcher.include_router(notification_router())
        dispatcher.include_router(tools_router(HELP))
        dispatcher.include_router(assistant_router())
        runner = await start_health_server(state, settings.health_port)
        state.polling_task = asyncio.create_task(
            dispatcher.start_polling(
                bot,
                db=state.pool,
                conversation=conversation,
                notifications=notification_store,
                http=session,
                allowed_updates=dispatcher.resolve_used_update_types(),
                close_bot_session=False,
            )
        )
        state.initialized = True
        worker_task = asyncio.create_task(worker.run())
        await state.polling_task
    finally:
        state.initialized = False
        if worker_task is not None:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        if state.polling_task and not state.polling_task.done():
            state.polling_task.cancel()
            await asyncio.gather(state.polling_task, return_exceptions=True)
        if runner:
            await runner.cleanup()
        try:
            await resources.aclose()
        finally:
            await bot.session.close()
            if state.pool:
                try:
                    async with asyncio.timeout(10):
                        await state.pool.close()
                except TimeoutError:
                    state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебный ассистент в Telegram")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
        settings.validate_llm()
    except ConfigError as exc:
        print(str(exc))
        return 1
    configure_logging(settings)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
    except Exception:
        logger.exception("Не удалось запустить бот. Проверьте БД, токен и прокси.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
