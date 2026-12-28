"""Selecciona el cliente según LLM_PROVIDER."""

from unified_async_llm.anthropic_client import AnthropicClient
from unified_async_llm.base import BaseLLMClient
from unified_async_llm.config import load_provider_config
from unified_async_llm.openai_client import OpenAIClient


class AsyncLLMManager:
    """Crea un cliente compatible con la interfaz común."""

    def create_client(self) -> BaseLLMClient:
        config = load_provider_config()
        if config.provider == "openai":
            return OpenAIClient(config)
        return AnthropicClient(config)
