"""Paid integration tests; explicitly opt in with LLM_SHIM_LIVE_DEEPINFRA=1."""

import math
import os

import pytest

from llm_shim.api.schemas.openai import ChatCompletionRequest, EmbeddingsRequest
from llm_shim.core.config import ProviderSettings, Settings
from llm_shim.services.chat import ChatService
from llm_shim.services.embeddings import EmbeddingsService

pytestmark = pytest.mark.skipif(
    os.getenv("LLM_SHIM_LIVE_DEEPINFRA") != "1" or not os.getenv("DEEPINFRA_API_KEY"),
    reason="paid DeepInfra tests require explicit opt-in and a credential",
)


def live_settings():
    return Settings.model_construct(
        providers={
            "deepinfra": ProviderSettings(
                backend="openai_compatible",
                chat_models=[
                    "meta-models/Muse-Glimmer-30B",
                    "meta-models/Muse-Glimmer-1.5-30B",
                ],
                embedding_models=["Qwen/Qwen3-Embedding-0.6B"],
                embedding_model_settings={"dimensions": 1024},
                openai_compatible={
                    "base_url": "https://api.deepinfra.com/v1/openai",
                    "api_key_env": "DEEPINFRA_API_KEY",
                },
            )
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["meta-models/Muse-Glimmer-30B", "meta-models/Muse-Glimmer-1.5-30B"]
)
async def test_live_chat(model):
    result = await ChatService(live_settings()).create(
        ChatCompletionRequest(
            model=f"deepinfra:{model}",
            messages=[{"role": "user", "content": "Say hello briefly."}],
            max_tokens=128,
        )
    )
    assert result.choices[0].message.content


@pytest.mark.asyncio
async def test_live_embedding_order():
    service = EmbeddingsService(live_settings())
    model = "deepinfra:Qwen/Qwen3-Embedding-0.6B"
    texts = ["A synthetic apple.", "A synthetic train."]
    batch = await service.create(EmbeddingsRequest(model=model, input=texts))
    singles = [
        await service.create(EmbeddingsRequest(model=model, input=text))
        for text in texts
    ]
    assert len(batch.data) == 2
    for vector, single in zip(batch.data, singles, strict=True):
        assert len(vector.embedding) == 1024
        assert all(math.isfinite(x) for x in vector.embedding)
        assert vector.embedding == pytest.approx(single.data[0].embedding, abs=1e-4)
