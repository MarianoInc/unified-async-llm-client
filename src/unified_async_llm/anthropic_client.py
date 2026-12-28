"""Implementación asíncrona del cliente de Anthropic."""

from collections.abc import AsyncIterator

from anthropic import (
    APIConnectionError,
    APIStatusError,
    AsyncAnthropic,
    NOT_GIVEN,
    NotGiven,
    RateLimitError,
)

from unified_async_llm.base import BaseLLMClient
from unified_async_llm.config import ProviderConfig
from unified_async_llm.errors import controlled_error
from unified_async_llm.schemas import ChatMessage, ModelConfig, ModelResponse


class AnthropicClient(BaseLLMClient):
    """Cliente basado en el SDK oficial AsyncAnthropic."""

    def __init__(self, config: ProviderConfig) -> None:
        self._client = AsyncAnthropic(api_key=config.api_key)
        self._model = config.model

    @staticmethod
    def _messages(
        messages: list[ChatMessage],
    ) -> tuple[str | NotGiven, list[dict[str, str]]]:
        system_messages = [message.content for message in messages if message.role == "system"]
        user_messages = [
            {"role": message.role, "content": message.content}
            for message in messages
            if message.role != "system"
        ]
        system = "\n".join(system_messages) if system_messages else NOT_GIVEN
        return system, user_messages

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        system, conversation = self._messages(messages)
        try:
            response = await self._client.messages.create(
                model=self._model,
                system=system,
                messages=conversation,
                max_tokens=config.max_tokens,
            )
        except RateLimitError:
            return ModelResponse(
                provider="anthropic",
                content=controlled_error("Anthropic", "rate_limit"),
                error=True,
            )
        except APIConnectionError:
            return ModelResponse(
                provider="anthropic",
                content=controlled_error("Anthropic", "connection"),
                error=True,
            )
        except APIStatusError:
            return ModelResponse(
                provider="anthropic",
                content=controlled_error("Anthropic", "provider"),
                error=True,
            )

        content = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        return ModelResponse(provider="anthropic", content=content)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        system, conversation = self._messages(messages)
        try:
            async with self._client.messages.stream(
                model=self._model,
                system=system,
                messages=conversation,
                max_tokens=config.max_tokens,
            ) as response:
                async for text in response.text_stream:
                    yield text
        except RateLimitError:
            yield controlled_error("Anthropic", "rate_limit")
        except APIConnectionError:
            yield controlled_error("Anthropic", "connection")
        except APIStatusError:
            yield controlled_error("Anthropic", "provider")

    async def close(self) -> None:
        await self._client.close()
