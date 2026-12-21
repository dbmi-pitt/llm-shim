import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import ValidationError

from llm_shim.api.schemas.openai import ChatCompletionRequest, EmbeddingsRequest
from llm_shim.core.config import ProviderSettings, Settings
from llm_shim.core.exceptions import BadRequestError, ProviderCallError
from llm_shim.services import openai_compatible
from llm_shim.services.chat import ChatService
from llm_shim.services.embeddings import EmbeddingsService


def settings():
    return Settings.model_construct(
        providers={
            "deepinfra": ProviderSettings(
                backend="openai_compatible",
                chat_models=["chat"],
                embedding_models=["embed"],
                openai_compatible={
                    "base_url": "https://example.test/v1/openai",
                    "api_key_env": "TEST_UPSTREAM_KEY",
                },
                embedding_model_settings={"dimensions": 2},
            )
        }
    )


@pytest.fixture
def upstream(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        payload = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "embed",
                    "usage": {"prompt_tokens": 2, "total_tokens": 2},
                    "data": [
                        {
                            "object": "embedding",
                            "index": i,
                            "embedding": [float(i), 1.0],
                        }
                        for i in reversed(range(len(payload["input"])))
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "chat",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    def client(**kwargs):
        return AsyncOpenAI(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            **kwargs,
        )

    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", client)
    monkeypatch.setenv("TEST_UPSTREAM_KEY", "provider-secret")
    return requests


@pytest.mark.asyncio
async def test_chat_and_embedding_wire_requests(upstream):
    config = settings()
    chat = await ChatService(config).create(
        ChatCompletionRequest(
            model="deepinfra:chat", messages=[{"role": "user", "content": "hi"}]
        )
    )
    result = await EmbeddingsService(config).create(
        EmbeddingsRequest(model="deepinfra:embed", input=["alpha", "beta"])
    )
    single = await EmbeddingsService(config).create(
        EmbeddingsRequest(model="deepinfra:embed", input="alpha")
    )
    assert chat.model == "deepinfra:chat" and chat.choices[0].message.content == "hello"
    assert result.model == "deepinfra:embed"
    assert [x.embedding for x in result.data] == [[0.0, 1.0], [1.0, 1.0]]
    assert len(single.data) == 1
    assert all(r.headers["authorization"] == "Bearer provider-secret" for r in upstream)
    assert upstream[0].url.path == "/v1/openai/chat/completions"
    assert json.loads(upstream[0].content)["model"] == "chat"
    body = json.loads(upstream[1].content)
    assert (
        body["model"] == "embed"
        and body["input"] == ["alpha", "beta"]
        and body["dimensions"] == 2
    )


@pytest.mark.asyncio
async def test_missing_key_and_allowlist(monkeypatch):
    monkeypatch.delenv("TEST_UPSTREAM_KEY", raising=False)
    service = ChatService(settings())
    with pytest.raises(ProviderCallError):
        await service.create(
            ChatCompletionRequest(
                model="deepinfra:chat", messages=[{"role": "user", "content": "hi"}]
            )
        )
    with pytest.raises(BadRequestError):
        await service.create(
            ChatCompletionRequest(
                model="deepinfra:other", messages=[{"role": "user", "content": "hi"}]
            )
        )


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/x",
        "https://user:pass@example.test",
        "https://example.test/?secret=1",
    ],
)
def test_invalid_endpoint(url):
    with pytest.raises(ValidationError):
        ProviderSettings(
            backend="openai_compatible",
            chat_models=["chat"],
            openai_compatible={"base_url": url, "api_key_env": "KEY"},
        )


@pytest.mark.asyncio
async def test_concurrent_provider_credentials(monkeypatch):
    seen = []

    async def handler(request):
        seen.append((request.url.host, request.headers["authorization"]))
        await asyncio.sleep(0)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "embed",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    def client(**kwargs):
        return AsyncOpenAI(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            **kwargs,
        )

    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", client)
    monkeypatch.setenv("FIRST_KEY", "first")
    monkeypatch.setenv("SECOND_KEY", "second")
    config = settings()
    config.providers = {
        name: ProviderSettings(
            backend="openai_compatible",
            embedding_models=["embed"],
            openai_compatible={
                "base_url": f"https://{name}.test/v1",
                "api_key_env": key,
            },
        )
        for name, key in [("first", "FIRST_KEY"), ("second", "SECOND_KEY")]
    }
    service = EmbeddingsService(config)
    await asyncio.gather(
        *(
            service.create(EmbeddingsRequest(model=f"{name}:embed", input="x"))
            for name in config.providers
        )
    )
    assert set(seen) == {
        ("first.test", "Bearer first"),
        ("second.test", "Bearer second"),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["status", "timeout", "wrong_dimensions", "wrong_indexes"]
)
async def test_upstream_failures_are_sanitized(monkeypatch, failure):
    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("private detail", request=request)
        if failure == "status":
            return httpx.Response(401, json={"error": {"message": "private detail"}})
        index = 2 if failure == "wrong_indexes" else 0
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "embed",
                "data": [{"object": "embedding", "index": index, "embedding": [1.0]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    def client(**kwargs):
        return AsyncOpenAI(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            **kwargs,
        )

    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", client)
    monkeypatch.setenv("TEST_UPSTREAM_KEY", "secret")
    with pytest.raises(ProviderCallError) as error:
        await EmbeddingsService(settings()).create(
            EmbeddingsRequest(model="deepinfra:embed", input="x")
        )
    assert "private detail" not in str(error.value)


@pytest.mark.asyncio
async def test_model_discovery():
    from llm_shim.services.models import ModelsService

    result = ModelsService(settings()).list()
    assert {entry.id for entry in result.data} == {"deepinfra:chat", "deepinfra:embed"}
