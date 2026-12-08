"""Единственное место чтения и проверки настроек приложения."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from aiogram.utils.token import TokenValidationError, validate_token
from dotenv import dotenv_values


class ConfigError(ValueError):
    """Ошибка настройки без секретных значений в сообщении."""


@dataclass(frozen=True)
class Settings:
    bot_token: str = field(repr=False)
    postgres_password: str = field(repr=False)
    telegram_proxy_url: str = field(default="", repr=False)
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_db: str = "bot"
    postgres_user: str = "bot"
    log_level: str = "INFO"
    health_port: int = 8080
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = field(default="", repr=False)
    llm_model: str = "openai/gpt-4.1-mini"
    llm_timeout: int = 30
    llm_max_tokens: int = 1024
    history_messages: int = 16
    context_bytes: int = 20000
    mcp_enabled: bool = True
    schedule_source: str = ""
    schedule_timezone: str = "Europe/Moscow"
    mcp_timeout: int = 20
    notification_interval: int = 5

    def validate_llm(self) -> None:
        if not self.llm_model.strip():
            raise ConfigError("LLM_MODEL: укажите имя модели.")
        address = urlsplit(self.llm_base_url)
        if address.hostname not in {"localhost", "127.0.0.1", "::1"} and not self.llm_api_key:
            raise ConfigError("LLM_API_KEY: задайте ключ выбранного провайдера.")

    @classmethod
    def load(
        cls, env_file: Path | str = ".env", *, environ: Mapping[str, str] | None = None
    ) -> "Settings":
        values = {
            **dotenv_values(env_file, interpolate=False),
            **(os.environ if environ is None else environ),
        }

        def value(key: str, default: str = "") -> str:
            return values.get(key) or default

        def port(key: str, default: str) -> int:
            return integer(key, default, 1, 65535)

        def integer(key: str, default: str, low: int, high: int) -> int:
            try:
                result = int(value(key, default))
                if not low <= result <= high:
                    raise ValueError
                return result
            except ValueError:
                raise ConfigError(f"{key}: нужно целое число от {low} до {high}.") from None

        token = value("BOT_TOKEN")
        try:
            validate_token(token)
        except TokenValidationError:
            raise ConfigError("BOT_TOKEN: укажите токен, полученный у BotFather.") from None
        password = value("POSTGRES_PASSWORD")
        if not password:
            raise ConfigError("POSTGRES_PASSWORD: пароль базы данных не задан.")
        proxy = value("TELEGRAM_PROXY_URL")
        if proxy:
            try:
                parsed = urlsplit(proxy)
                if (
                    parsed.scheme not in {"http", "socks5"}
                    or not parsed.hostname
                    or not parsed.port
                    or parsed.path not in {"", "/"}
                    or parsed.query
                    or parsed.fragment
                ):
                    raise ValueError
            except ValueError:
                raise ConfigError(
                    "TELEGRAM_PROXY_URL: нужен http://host:port или socks5://host:port; "
                    "при необходимости добавьте user:password@."
                ) from None
        level = value("LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigError("LOG_LEVEL: используйте DEBUG, INFO, WARNING, ERROR или CRITICAL.")
        base_url = value("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        try:
            address = urlsplit(base_url)
            local = address.hostname in {"localhost", "127.0.0.1", "::1"}
            if (
                address.scheme not in {"http", "https"}
                or not address.hostname
                or address.username is not None
                or address.query
                or address.fragment
                or (address.scheme == "http" and not local)
            ):
                raise ValueError
            _ = address.port
        except ValueError:
            raise ConfigError("LLM_BASE_URL: укажите адрес API без учётных данных.") from None
        from app.reminder_time import zone

        schedule_timezone = value("SCHEDULE_TIMEZONE", "Europe/Moscow")
        try:
            zone(schedule_timezone)
        except ValueError:
            raise ConfigError("SCHEDULE_TIMEZONE: укажите существующую IANA-зону.") from None
        enabled = value("MCP_ENABLED", "1")
        if enabled not in {"0", "1"}:
            raise ConfigError("MCP_ENABLED: укажите 0 или 1.")
        return cls(
            bot_token=token,
            postgres_password=password,
            telegram_proxy_url=proxy,
            postgres_host=value("POSTGRES_HOST", "127.0.0.1"),
            postgres_port=port("POSTGRES_PORT", "5432"),
            postgres_db=value("POSTGRES_DB", "bot"),
            postgres_user=value("POSTGRES_USER", "bot"),
            log_level=level,
            health_port=port("HEALTH_PORT", "8080"),
            llm_base_url=base_url,
            llm_api_key=value("LLM_API_KEY"),
            llm_model=value("LLM_MODEL", "openai/gpt-4.1-mini"),
            llm_timeout=integer("LLM_TIMEOUT", "30", 1, 120),
            llm_max_tokens=integer("LLM_MAX_TOKENS", "1024", 16, 8192),
            history_messages=integer("HISTORY_MESSAGES", "16", 0, 100),
            context_bytes=integer("CONTEXT_BYTES", "20000", 1024, 500000),
            mcp_enabled=enabled == "1",
            schedule_source=value("SCHEDULE_SOURCE"),
            schedule_timezone=schedule_timezone,
            mcp_timeout=integer("MCP_TIMEOUT", "20", 1, 120),
            notification_interval=integer("NOTIFICATION_INTERVAL", "5", 1, 60),
        )
