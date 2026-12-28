"""Ejecuta una pregunta breve en modo normal y en streaming."""

import asyncio

from unified_async_llm import AsyncLLMManager, ChatMessage, ModelConfig


async def main() -> None:
    try:
        client = AsyncLLMManager().create_client()
    except ValueError as error:
        print(f"❌ {error}")
        return

    messages = [
        ChatMessage(
            role="system",
            content="Sos un profesor de física. Respondé en dos oraciones.",
        ),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig(max_tokens=1000)

    try:
        print("--- Modo normal ---")
        response = await client.generate(messages, config)
        if response.error:
            print(f"❌ {response.content}")
        else:
            print(f"[{response.provider}] {response.content}")

        print("\n--- Modo streaming ---")
        async for part in client.stream(messages, config):
            print(part, end="", flush=True)
        print()
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
