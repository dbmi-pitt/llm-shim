"""Explicit clients for configured OpenAI-compatible inference endpoints."""

import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import RequestUsage

from llm_shim.core.config import OpenAICompatibleSettings
from llm_shim.core.exceptions import ProviderCallError, ProviderConfigError
from llm_shim.core.utils import environment_override_lock


@asynccontextmanager
async def compatible_provider(
    settings: OpenAICompatibleSettings,
) -> AsyncIterator[OpenAIProvider]:
    """Own the client for one request and never fall back to ambient OpenAI keys."""
    async with environment_override_lock:
        key = os.getenv(settings.api_key_env)
    if not key or not key.strip():
        raise ProviderConfigError("A required provider credential is unavailable")
    async with AsyncOpenAI(
        api_key=key, base_url=settings.base_url, max_retries=0
    ) as client:
        yield OpenAIProvider(openai_client=client)


def chat_model(name: str, provider: OpenAIProvider) -> OpenAIChatModel:
    """Build a chat model using the unprefixed upstream model name."""
    return OpenAIChatModel(name, provider=provider)


async def embeddings(
    name: str, provider: OpenAIProvider, inputs: list[str], settings: dict | None
) -> tuple[list[list[float]], RequestUsage]:
    """Collect indexed upstream vectors in input order, validating their shape.

    Pydantic AI 1.75 discards response indexes, so retain them at the SDK
    boundary instead of associating vectors by response position.
    """
    dimensions = (settings or {}).get("dimensions")
    kwargs = {
        k: v
        for k, v in (settings or {}).items()
        if k in {"dimensions", "extra_headers", "extra_body"}
    }
    response = await provider.client.embeddings.create(
        model=name, input=inputs, **kwargs
    )
    indexes = [item.index for item in response.data]
    if sorted(indexes) != list(range(len(inputs))):
        raise ProviderCallError("Provider returned invalid embedding indexes")
    vectors = []
    for item in sorted(response.data, key=lambda item: item.index):
        vector = list(item.embedding)
        if not vector or any(not math.isfinite(x) for x in vector):
            raise ProviderCallError("Provider returned an invalid embedding vector")
        if dimensions is not None and len(vector) != dimensions:
            raise ProviderCallError(
                "Provider returned an unexpected embedding dimension"
            )
        if vectors and len(vector) != len(vectors[0]):
            raise ProviderCallError(
                "Provider returned inconsistent embedding dimensions"
            )
        vectors.append(vector)
    usage = RequestUsage(
        input_tokens=response.usage.prompt_tokens if response.usage else 0
    )
    return vectors, usage
