"""Model-specific reasoning/effort capability detection tests."""

import unittest

from model.capabilities import (
    anthropic_model_capabilities,
    effort_label,
    ollama_model_capabilities,
    openai_compatible_model_capabilities,
    remote_model_capabilities,
    supported_effort_levels,
)


class ModelCapabilityTests(unittest.TestCase):
    def test_openai_models_receive_only_their_documented_effort_values(self):
        astra = openai_compatible_model_capabilities("gpt-6.2-astra")
        self.assertEqual(
            supported_effort_levels(astra),
            ("low", "medium", "high", "xhigh", "max"),
        )
        self.assertNotIn("none", supported_effort_levels(astra))
        self.assertTrue(astra["supports_thinking"])

        terra = openai_compatible_model_capabilities("gpt-6.1-terra")
        self.assertEqual(
            supported_effort_levels(terra),
            ("none", "low", "medium", "high", "xhigh", "max"),
        )

        gpt55 = openai_compatible_model_capabilities("gpt-5.5")
        self.assertEqual(
            supported_effort_levels(gpt55),
            ("none", "low", "medium", "high", "xhigh"),
        )
        self.assertNotIn("max", supported_effort_levels(gpt55))

    def test_openai_compatible_metadata_can_enable_reasoning_without_faking_effort(self):
        capabilities = openai_compatible_model_capabilities(
            "gateway/acme-reasoner",
            supported_parameters=["reasoning_effort"],
        )
        self.assertTrue(capabilities["supports_thinking"])
        self.assertFalse(capabilities["supports_effort"])
        self.assertEqual(supported_effort_levels(capabilities), ())

    def test_unknown_remote_models_fail_closed(self):
        capabilities = openai_compatible_model_capabilities(
            "gateway/unknown-model",
            supported_parameters=[],
        )
        self.assertFalse(capabilities["supports_thinking"])
        self.assertFalse(capabilities["supports_effort"])
        self.assertEqual(supported_effort_levels(capabilities), ())

    def test_ollama_binary_thinking_metadata_is_not_mistaken_for_effort_levels(self):
        capabilities = ollama_model_capabilities({
            "thinking": {"values": [False, True], "default": True},
            "capabilities": ["completion", "thinking"],
        })
        self.assertTrue(capabilities["supports_thinking"])
        self.assertTrue(capabilities["can_disable_thinking"])
        self.assertEqual(supported_effort_levels(capabilities), ())

    def test_ollama_native_tool_support_comes_from_api_show_capabilities(self):
        supported = ollama_model_capabilities({
            "capabilities": ["completion", "tools", "thinking"],
        })
        unsupported = ollama_model_capabilities({
            "capabilities": ["completion", "thinking"],
        })
        unknown = ollama_model_capabilities({"thinking": {}})

        self.assertTrue(supported["supports_tool_calls"])
        self.assertFalse(unsupported["supports_tool_calls"])
        self.assertIsNone(unknown["supports_tool_calls"])

    def test_ollama_effort_levels_follow_show_metadata_order_and_default(self):
        capabilities = ollama_model_capabilities({
            "thinking": {"values": ["high", "low"], "default": "high"},
        })
        self.assertTrue(capabilities["supports_thinking"])
        self.assertEqual(supported_effort_levels(capabilities), ("low", "high"))
        self.assertEqual(capabilities["default_effort"], "high")

    def test_ollama_explicit_false_is_not_thinking_support(self):
        capabilities = ollama_model_capabilities({
            "thinking": {"values": [False], "default": False},
            "capabilities": ["completion"],
        })
        self.assertFalse(capabilities["supports_thinking"])
        self.assertEqual(supported_effort_levels(capabilities), ())

    def test_anthropic_opus_55_is_always_on_with_model_specific_default(self):
        capabilities = anthropic_model_capabilities("claude-opus-5-5")
        self.assertTrue(capabilities["supports_thinking"])
        self.assertFalse(capabilities["can_disable_thinking"])
        self.assertEqual(
            supported_effort_levels(capabilities),
            ("low", "medium", "high", "xhigh", "max"),
        )
        self.assertEqual(capabilities["default_effort"], "medium")

    def test_anthropic_sonnet_55_default_and_disable_capability(self):
        capabilities = remote_model_capabilities(
            "claude-sonnet-5-5", provider="anthropic"
        )
        self.assertTrue(capabilities["supports_thinking"])
        self.assertTrue(capabilities["can_disable_thinking"])
        self.assertEqual(capabilities["default_effort"], "high")
        self.assertEqual(
            supported_effort_levels(capabilities),
            ("low", "medium", "high", "xhigh", "max"),
        )

    def test_anthropic_46_does_not_receive_unsupported_xhigh(self):
        capabilities = anthropic_model_capabilities("claude-opus-4-6")
        self.assertEqual(
            supported_effort_levels(capabilities),
            ("low", "medium", "high", "max"),
        )
        self.assertNotIn("xhigh", supported_effort_levels(capabilities))

    def test_unknown_anthropic_alias_fails_closed(self):
        capabilities = anthropic_model_capabilities("claude-custom-alias")
        self.assertFalse(capabilities["supports_thinking"])
        self.assertEqual(supported_effort_levels(capabilities), ())

    def test_effort_labels_are_display_only_and_canonical_values_are_preserved(self):
        self.assertEqual(effort_label("xhigh"), "Extra high")
        self.assertEqual(effort_label("medium"), "Medium")


if __name__ == "__main__":
    unittest.main()
