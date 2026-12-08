from dataclasses import replace

import pytest
from aiohttp import ClientSession, web

from app.config import Settings
from app.llm import Model, ModelError


@pytest.mark.parametrize(
    ("status", "data", "expected"),
    [
        (
            200,
            {
                "choices": [{"message": {"content": "Готово"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 3},
            },
            "ok",
        ),
        (200, {"choices": [{"message": {"content": "  "}}]}, "empty"),
        (401, {}, "auth"),
        (402, {}, "quota"),
        (404, {}, "endpoint"),
        (429, {}, "rate_limit"),
        (429, {"error": {"code": "insufficient_quota"}}, "quota"),
        (503, {}, "unavailable"),
    ],
)
async def test_actual_http_payload_and_handling(unused_tcp_port, status, data, expected):
    calls = []

    async def handle(request):
        calls.append((await request.json(), request.headers["Authorization"]))
        return web.json_response(data, status=status)

    route = web.Application()
    route.router.add_post("/v1/chat/completions", handle)
    runner = web.AppRunner(route)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
        settings = replace(
            Settings(bot_token="unused", postgres_password="unused"),
            llm_model="test-model",
            llm_api_key="test-key",
            llm_max_tokens=256,
            llm_base_url=f"http://127.0.0.1:{unused_tcp_port}/v1",
        )
        messages = [
            {"role": "system", "content": "правила"},
            {"role": "user", "content": "вопрос"},
        ]
        async with ClientSession() as session:
            model = Model(session, settings)
            if expected == "ok":
                completion = await model.complete(messages, 0.3)
                assert (
                    completion.text,
                    completion.prompt_tokens,
                    completion.completion_tokens,
                ) == (
                    "Готово",
                    15,
                    3,
                )
            else:
                with pytest.raises(ModelError, match=expected):
                    await model.complete(messages, 0.3)
        assert calls == [
            (
                {
                    "messages": messages,
                    "model": "test-model",
                    "temperature": 0.3,
                    "max_tokens": 256,
                },
                "Bearer test-key",
            )
        ]
    finally:
        await runner.cleanup()
