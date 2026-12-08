import logging
from dataclasses import dataclass
from time import monotonic
from typing import TypedDict
from uuid import uuid4

from aiohttp import ClientError, ClientSession, ClientTimeout

from app.config import Settings
from app.traces import span

logger = logging.getLogger(__name__)


class Message(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None


class ModelError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


ERRORS = {
    "timeout": "Модель не успела ответить. Попробуйте ещё раз.",
    "empty": "Модель прислала пустой ответ. Попробуйте переформулировать запрос.",
    "rate_limit": "Модель получает слишком много запросов. Попробуйте позже.",
    "quota": "Лимит аккаунта модели исчерпан. Попробуйте позже.",
    "context": "Запрос слишком длинный. Сократите его и отправьте снова.",
}
UNAVAILABLE = "Модель сейчас недоступна. Попробуйте позже."


def usage_value(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


class Model:
    def __init__(self, session: ClientSession, settings: Settings):
        self.session = session
        self.settings = settings

    async def complete(
        self, messages: list[Message], temperature: float, *, json_output: bool = False
    ) -> Completion:
        with span("llm", "completion", model=self.settings.llm_model) as trace:
            try:
                result = await self._request(messages, temperature, json_output)
            except ModelError as exc:
                trace.status = exc.code
                raise
            trace.input_tokens = result.prompt_tokens
            trace.output_tokens = result.completion_tokens
            return result

    async def _request(
        self, messages: list[Message], temperature: float, json_output: bool
    ) -> Completion:
        settings = self.settings
        payload = {
            "model": settings.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": settings.llm_max_tokens,
        }
        if json_output:
            payload["response_format"] = {"type": "json_object"}
        headers = (
            {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        )
        request = uuid4().hex
        start = monotonic()
        result = "error"
        logger.info("llm.begin request=%s model=%s", request, settings.llm_model)
        try:
            async with self.session.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers=headers,
                timeout=ClientTimeout(total=settings.llm_timeout),
                allow_redirects=False,
            ) as response:
                if response.status >= 300:
                    code = {401: "auth", 402: "quota", 404: "endpoint", 429: "rate_limit"}.get(
                        response.status, "unavailable"
                    )
                    if response.status == 429:
                        try:
                            detail = (await response.json()).get("error") or {}
                            if isinstance(detail, dict) and detail.get("code") in {
                                "insufficient_quota",
                                "billing_hard_limit_reached",
                            }:
                                code = "quota"
                        except (ClientError, ValueError, AttributeError):
                            pass
                    raise ModelError(code)
                data = await response.json()
            content = data["choices"][0]["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                raise ModelError("empty")
            usage = data.get("usage")
            if not isinstance(usage, dict):
                usage = {}
            model = data.get("model")
            result = "ok"
            return Completion(
                content,
                model
                if isinstance(model, str) and model == settings.llm_model
                else settings.llm_model,
                usage_value(usage.get("prompt_tokens")),
                usage_value(usage.get("completion_tokens")),
            )
        except ModelError as exc:
            result = exc.code
            raise
        except TimeoutError:
            result = "timeout"
            raise ModelError(result) from None
        except (ClientError, ValueError, KeyError, IndexError, AttributeError, TypeError):
            result = "unavailable"
            raise ModelError(result) from None
        finally:
            logger.info(
                "llm.end request=%s result=%s duration_ms=%d",
                request,
                result,
                (monotonic() - start) * 1000,
            )
