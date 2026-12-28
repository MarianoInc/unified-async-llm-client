"""Interfaz común para clientes asíncronos de LLM."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from unified_async_llm.schemas import ChatMessage, ModelConfig, ModelResponse


class BaseLLMClient(ABC):
    """Contrato que implementan los clientes de cada proveedor."""

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        """Genera y devuelve la respuesta completa."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Devuelve fragmentos de texto a medida que llegan."""

    @abstractmethod
    async def close(self) -> None:
        """Cierra el cliente HTTP asíncrono del proveedor."""
