"""Modelos de entrada y salida validados con Pydantic."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Parámetros de generación compartidos entre proveedores."""

    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int = Field(default=1000, gt=0)


class ModelResponse(BaseModel):
    """Respuesta completa de cualquier proveedor."""

    provider: Literal["openai", "anthropic"]
    content: str
    error: bool = False
