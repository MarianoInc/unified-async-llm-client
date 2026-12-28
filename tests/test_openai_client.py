import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from unified_async_llm.config import ProviderConfig
from unified_async_llm.openai_client import OpenAIClient
from unified_async_llm.schemas import ChatMessage, ModelConfig


class OpenAIClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_yields_text_chunks_as_they_arrive(self) -> None:
        class FakeStream:
            def __init__(self) -> None:
                self._chunks = iter(
                    [
                        SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hola"))]
                        ),
                        SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(content=" mundo"))]
                        ),
                    ]
                )

            async def __aenter__(self) -> "FakeStream":
                return self

            async def __aexit__(self, *_: object) -> None:
                return None

            def __aiter__(self) -> "FakeStream":
                return self

            async def __anext__(self) -> SimpleNamespace:
                try:
                    return next(self._chunks)
                except StopIteration:
                    raise StopAsyncIteration from None

        create = AsyncMock(return_value=FakeStream())
        client = OpenAIClient(
            ProviderConfig(provider="openai", api_key="test-key", model="test-model")
        )
        client._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        parts = [
            part
            async for part in client.stream(
                [ChatMessage(role="user", content="Hola")], ModelConfig()
            )
        ]

        self.assertEqual(parts, ["Hola", " mundo"])
        self.assertTrue(create.await_args.kwargs["stream"])

    async def test_generate_omits_unspecified_temperature_and_accepts_empty_content(self) -> None:
        create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
            )
        )
        client = OpenAIClient(
            ProviderConfig(provider="openai", api_key="test-key", model="test-model")
        )
        client._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        response = await client.generate(
            [ChatMessage(role="user", content="Hola")], ModelConfig(max_tokens=1000)
        )

        self.assertEqual(response.content, "")
        self.assertNotIn("temperature", create.await_args.kwargs)
        self.assertEqual(create.await_args.kwargs["max_completion_tokens"], 1000)

    async def test_generate_returns_controlled_rate_limit_error(self) -> None:
        class FakeRateLimitError(Exception):
            pass

        create = AsyncMock(side_effect=FakeRateLimitError())
        client = OpenAIClient(
            ProviderConfig(provider="openai", api_key="test-key", model="test-model")
        )
        client._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        with patch("unified_async_llm.openai_client.RateLimitError", FakeRateLimitError):
            response = await client.generate(
                [ChatMessage(role="user", content="Hola")], ModelConfig()
            )

        self.assertTrue(response.error)
        self.assertIn("límite", response.content)


if __name__ == "__main__":
    unittest.main()
