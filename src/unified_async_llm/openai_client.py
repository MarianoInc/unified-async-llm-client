"""Implementación asíncrona del cliente de OpenAI."""

from collections.abc import AsyncIterator

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError

from unified_async_llm.base import BaseLLMClient
from unified_async_llm.config import ProviderConfig
from unified_async_llm.errors import controlled_error
from unified_async_llm.schemas import ChatMessage, ModelConfig, ModelResponse


class OpenAIClient(BaseLLMClient):
    """Cliente basado en el SDK oficial AsyncOpenAI."""

    def __init__(self, config: ProviderConfig) -> None:
        self._client = AsyncOpenAI(api_key=config.api_key)
        self._model = config.model

    @staticmethod
    def _options(config: ModelConfig) -> dict[str, int | float]:
        options: dict[str, int | float] = {
            "max_completion_tokens": config.max_tokens,
        }
        if config.temperature is not None:
            options["temperature"] = config.temperature
        return options

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[message.model_dump() for message in messages],
                **self._options(config),
            )
        except RateLimitError:
            return ModelResponse(
                provider="openai",
                content=controlled_error("OpenAI", "rate_limit"),
                error=True,
            )
        except APIConnectionError:
            return ModelResponse(
                provider="openai",
                content=controlled_error("OpenAI", "connection"),
                error=True,
            )
        except APIStatusError:
            return ModelResponse(
                provider="openai",
                content=controlled_error("OpenAI", "provider"),
                error=True,
            )

        content = response.choices[0].message.content or ""
        return ModelResponse(provider="openai", content=content)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[message.model_dump() for message in messages],
                stream=True,
                **self._options(config),
            )
            async with response:
                async for chunk in response:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
        except RateLimitError:
            yield controlled_error("OpenAI", "rate_limit")
        except APIConnectionError:
            yield controlled_error("OpenAI", "connection")
        except APIStatusError:
            yield controlled_error("OpenAI", "provider")

    async def close(self) -> None:
        await self._client.close()
