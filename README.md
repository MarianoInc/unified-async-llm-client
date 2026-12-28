# Unified Async LLM Client

Cliente asíncrono sencillo para intercambiar entre OpenAI y Anthropic usando una interfaz común. Incluye generación completa, streaming, validación con Pydantic y mensajes controlados para errores de conexión, rate limit y errores HTTP del proveedor.

## Requisitos

- Python 3.12
- Una API key de OpenAI o Anthropic

## Instalación

En Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
Copy-Item .env.example .env
```

En macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

Editá `.env` y completá el proveedor y la clave correspondiente:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=tu_clave
OPENAI_MODEL=gpt-4.1-mini

ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-3-5-haiku-latest
```

Para usar Anthropic, cambiá `LLM_PROVIDER=anthropic` y completá `ANTHROPIC_API_KEY`. Los nombres de modelo pueden ajustarse a los habilitados en tu cuenta. Nunca subas `.env` ni claves reales al repositorio; `.gitignore` ya excluye ese archivo.

## Ejecución

```bash
python main.py
```

El script pregunta “¿Qué es la entropía?” primero con `generate()` y luego con `stream()`. Ambos clientes usan los SDK asíncronos oficiales. En OpenAI, `temperature` se omite si queda en `None`, para que los modelos que solo aceptan el valor predeterminado no rechacen la petición.

## Uso desde Python

```python
from unified_async_llm import AsyncLLMManager, ChatMessage, ModelConfig

client = AsyncLLMManager().create_client()
messages = [ChatMessage(role="user", content="¿Qué es la entropía?")]
config = ModelConfig(max_tokens=500)

try:
    response = await client.generate(messages, config)
    print(response.content)

    async for token in client.stream(messages, config):
        print(token, end="", flush=True)
finally:
    await client.close()
```

`ModelConfig.temperature` es opcional y, si se indica, debe estar entre 0 y 2. `max_tokens` debe ser mayor que cero. Anthropic recibe `max_tokens` y OpenAI `max_completion_tokens`; el parámetro `temperature` solo se envía a OpenAI cuando se solicita explícitamente.

## Estructura

```text
.
├── main.py
├── pyproject.toml
├── .env.example
├── src/
│   └── unified_async_llm/
│       ├── anthropic_client.py
│       ├── base.py
│       ├── config.py
│       ├── errors.py
│       ├── manager.py
│       ├── openai_client.py
│       └── schemas.py
└── tests/
```
