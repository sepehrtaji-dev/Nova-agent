import os
import unittest
from unittest.mock import patch

from model.openai_responses import OpenAIResponsesBrain
from model.provider import build_brain


class ProviderSelectionTests(unittest.TestCase):
    def test_official_openai_responses_only_model_selects_responses_adapter(self):
        env = {
            "NOVA_PROVIDER": "remote",
            "NOVA_API_PROVIDER": "openai",
            "NOVA_API_KEY": "test-key",
            "NOVA_API_MODEL": "gpt-6.3-astra",
            "NOVA_API_BASE_URL": "https://api.openai.com/v1",
            "NOVA_API_PROTOCOL": "auto",
        }
        with patch.dict(os.environ, env, clear=False):
            brain = build_brain()
        self.assertIsInstance(brain, OpenAIResponsesBrain)

    def test_custom_openai_compatible_gateway_keeps_chat_completions_by_default(self):
        env = {
            "NOVA_PROVIDER": "remote",
            "NOVA_API_PROVIDER": "openai",
            "NOVA_API_KEY": "test-key",
            "NOVA_API_MODEL": "gpt-6.3-astra",
            "NOVA_API_BASE_URL": "https://gateway.example/v1",
            "NOVA_API_PROTOCOL": "auto",
        }
        with patch.dict(os.environ, env, clear=False):
            brain = build_brain()
        self.assertNotIsInstance(brain, OpenAIResponsesBrain)

    def test_custom_gateway_can_explicitly_select_responses_protocol(self):
        env = {
            "NOVA_PROVIDER": "remote",
            "NOVA_API_PROVIDER": "openai",
            "NOVA_API_KEY": "test-key",
            "NOVA_API_MODEL": "custom-reasoning-model",
            "NOVA_API_BASE_URL": "https://gateway.example/v1",
            "NOVA_API_PROTOCOL": "responses",
        }
        with patch.dict(os.environ, env, clear=False):
            brain = build_brain()
        self.assertIsInstance(brain, OpenAIResponsesBrain)


if __name__ == "__main__":
    unittest.main()
