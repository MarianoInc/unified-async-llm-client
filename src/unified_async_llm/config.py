"""Carga y valida la configuración del proveedor desde el entorno."""

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    """Configuración del proveedor seleccionado."""

    provider: Literal["openai", "anthropic"]
    api_key: str = Field(min_length=1)
    model: str = Field(min_length=1)


def load_provider_config() -> ProviderConfig:
    """Lee el .env y valida las variables necesarias para el proveedor elegido."""

    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
        key_name = "OPENAI_API_KEY"
    elif provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest").strip()
        key_name = "ANTHROPIC_API_KEY"
    else:
        raise ValueError("LLM_PROVIDER debe ser 'openai' o 'anthropic'.")

    if not api_key:
        raise ValueError(f"Falta {key_name}; agregala al archivo .env.")

    if provider == "openai":
        return ProviderConfig(provider="openai", api_key=api_key, model=model)
    return ProviderConfig(provider="anthropic", api_key=api_key, model=model)
