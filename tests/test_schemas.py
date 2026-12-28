import unittest

from pydantic import ValidationError

from unified_async_llm.schemas import ChatMessage, ModelConfig


class SchemaTests(unittest.TestCase):
    def test_chat_message_accepts_supported_roles(self) -> None:
        message = ChatMessage(role="user", content="Hola")
        self.assertEqual(message.role, "user")

    def test_model_config_omits_temperature_by_default(self) -> None:
        config = ModelConfig(max_tokens=1000)
        self.assertIsNone(config.temperature)

    def test_model_config_rejects_out_of_range_values(self) -> None:
        for values in (
            {"temperature": -0.1},
            {"temperature": 2.1},
            {"max_tokens": 0},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                ModelConfig(**values)


if __name__ == "__main__":
    unittest.main()
