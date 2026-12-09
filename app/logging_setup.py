import logging
from urllib.parse import unquote, urlsplit

from app.config import Settings


def redact_url_credentials(text: str) -> str:
    for scheme in ("http://", "https://", "socks5://"):
        head, *parts = text.split(scheme)
        for index, part in enumerate(parts):
            authority, at, rest = part.partition("@")
            username, colon, password = authority.partition(":")
            if (
                at
                and colon
                and username
                and password
                and "/" not in authority
                and not any(char.isspace() for char in authority)
            ):
                parts[index] = f"[скрыто]@{rest}"
        text = scheme.join([head, *parts])
    return text


class SecretFilter(logging.Filter):
    def __init__(self, secrets: list[str]):
        super().__init__()
        self.secrets = sorted({s for s in secrets if s}, key=len, reverse=True)

    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        if record.exc_info:
            text += "\n" + logging.Formatter().formatException(record.exc_info)
        if record.stack_info:
            text += "\n" + record.stack_info
        for secret in self.secrets:
            text = text.replace(secret, "[скрыто]")
        text = redact_url_credentials(text)
        record.msg, record.args = text, ()
        record.exc_info = record.exc_text = record.stack_info = None
        return True


def configure_logging(settings: Settings) -> None:
    proxy = urlsplit(settings.telegram_proxy_url)
    handler = logging.StreamHandler()
    handler.addFilter(
        SecretFilter(
            [
                settings.bot_token,
                settings.llm_api_key,
                settings.postgres_password,
                settings.telegram_proxy_url,
                proxy.password or "",
                unquote(proxy.password or ""),
            ]
        )
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=settings.log_level, handlers=[handler], force=True)
