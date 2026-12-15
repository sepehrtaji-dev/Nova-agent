import unittest
from unittest.mock import Mock

from model.effort import EffortAwareBrain
from model.remote import OpenAICompatibleBrain


def capabilities(levels, *, supports_thinking=True, default="medium", summary=False):
    return {
        "supports_thinking": supports_thinking,
        "effort_levels": tuple(levels),
        "supports_effort": bool(levels),
        "default_effort": default,
        "can_disable_thinking": True,
        "summary_channel": summary,
        "source": "unit-test-model-metadata",
    }


class EffortAwareBrainTests(unittest.TestCase):
    def make_remote(self, levels=("low", "medium", "high", "xhigh", "max")):
        backend = Mock(spec=OpenAICompatibleBrain)
        wrapped = EffortAwareBrain(backend)
        wrapped.set_model_capabilities(capabilities(levels))
        wrapped.set_effort("medium")
        return backend, wrapped

    def test_novacode_preset_maps_to_high_when_supported(self):
        backend, wrapped = self.make_remote(("low", "medium", "high"))
        wrapped.set_effort("novacode")
        self.assertEqual(wrapped.effort, "high")
        wrapped.generate("hi")
        self.assertEqual(
            backend.generate.call_args.kwargs["options"]["reasoning_effort"], "high"
        )

    def test_remote_medium_sends_the_advertised_reasoning_effort(self):
        backend, wrapped = self.make_remote()
        wrapped.set_effort("medium")
        wrapped.generate("hi")
        self.assertEqual(
            backend.generate.call_args.kwargs["options"]["reasoning_effort"], "medium"
        )

    def test_remote_max_is_preserved_when_the_model_advertises_it(self):
        backend, wrapped = self.make_remote()
        wrapped.set_effort("max")
        wrapped.generate("hi")
        self.assertEqual(
            backend.generate.call_args.kwargs["options"]["reasoning_effort"], "max"
        )

    def test_remote_does_not_send_effort_values_the_model_does_not_advertise(self):
        backend, wrapped = self.make_remote(("low", "medium", "high"))
        wrapped.set_effort("max")
        wrapped.generate("hi")
        sent = backend.generate.call_args.kwargs["options"]
        self.assertEqual(sent["reasoning_effort"], "medium")
        self.assertNotEqual(sent["reasoning_effort"], "max")

    def test_remote_off_omits_reasoning_effort(self):
        backend, wrapped = self.make_remote()
        wrapped.set_effort("off")
        wrapped.generate("hi")
        self.assertNotIn("reasoning_effort", backend.generate.call_args.kwargs["options"])

    def test_unknown_capabilities_preserve_selected_effort(self):
        backend = Mock(spec=OpenAICompatibleBrain)
        wrapped = EffortAwareBrain(backend, "high")
        self.assertEqual(wrapped.effort, "high")
        wrapped.set_model_capabilities(capabilities(()))
        self.assertEqual(wrapped.effort, "high")
        wrapped.generate("hi")
        self.assertNotIn("reasoning_effort", backend.generate.call_args.kwargs["options"])

    def test_failed_capability_probe_preserves_selected_effort(self):
        backend = Mock(spec=OpenAICompatibleBrain)
        wrapped = EffortAwareBrain(backend, "max")
        wrapped.set_model_capabilities({
            **capabilities(()),
            "probe_error": "endpoint unavailable",
        })
        self.assertEqual(wrapped.effort, "max")

    def test_failed_capability_probe_is_not_kept_as_wrapper_override(self):
        backend = Mock()
        backend.get_model_capabilities.return_value = capabilities(
            ("low", "medium", "high")
        )
        wrapped = EffortAwareBrain(backend, "high")
        backend.get_model_capabilities.reset_mock()
        wrapped.set_model_capabilities({
            **capabilities(()),
            "probe_error": "temporary endpoint failure",
        })
        backend.set_model_capabilities.assert_not_called()
        self.assertTrue(wrapped.supports_thinking())
        backend.get_model_capabilities.assert_called_once_with()

    def test_binary_thinking_uses_safe_native_default_without_erasing_preference(self):
        from model.ollama import OllamaBrain

        backend = Mock(spec=OllamaBrain)
        backend.think_value_for_effort.side_effect = lambda value: value
        wrapped = EffortAwareBrain(backend, "high")
        wrapped.set_model_capabilities({
            **capabilities((), supports_thinking=True),
            "can_disable_thinking": False,
        })
        wrapped.set_thinking_enabled(True)
        wrapped.generate("hi")
        self.assertEqual(wrapped.effort, "high")
        self.assertEqual(backend.generate.call_args.kwargs["think"], "medium")

    def test_native_tool_calls_receive_remote_effort(self):
        backend, wrapped = self.make_remote()
        backend.generate_tool_turn.return_value = {"content": "ok", "tool_calls": []}
        wrapped.set_effort("high")
        wrapped.generate_tool_turn(
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            system_prompt="Nova",
        )
        self.assertEqual(
            backend.generate_tool_turn.call_args.kwargs["options"]["reasoning_effort"],
            "high",
        )

    def test_advertised_missing_tool_support_disables_native_tool_loop(self):
        class ModelWithoutTools:
            def generate(self, prompt, **kwargs):
                return "hello"

            def generate_tool_turn(self, **kwargs):
                return {"content": "not used", "tool_calls": []}

            def get_model_capabilities(self):
                return {"supports_tool_calls": False}

        wrapped = EffortAwareBrain(ModelWithoutTools())
        self.assertFalse(wrapped.supports_tool_calls)

    def test_advertised_tool_support_enables_native_tool_loop(self):
        class ModelWithTools:
            def generate_tool_turn(self, **kwargs):
                return {"content": "", "tool_calls": []}

            def get_model_capabilities(self):
                return {"supports_tool_calls": True}

        wrapped = EffortAwareBrain(ModelWithTools())
        self.assertTrue(wrapped.supports_tool_calls)

    def test_native_tool_calls_are_detected_only_when_backend_supports_them(self):
        class PlainBrain:
            def generate(self, prompt, **kwargs):
                return "hello"

        self.assertFalse(EffortAwareBrain(PlainBrain()).supports_tool_calls)
        self.assertTrue(EffortAwareBrain(Mock(spec=OpenAICompatibleBrain)).supports_tool_calls)

    def test_local_maps_effort_to_ollama_using_advertised_metadata(self):
        from model.ollama import OllamaBrain

        backend = Mock(spec=OllamaBrain)
        backend.think_value_for_effort.side_effect = lambda effort: effort
        wrapped = EffortAwareBrain(backend)
        wrapped.set_model_capabilities(capabilities(("low", "medium", "high")))
        wrapped.set_effort("high")
        wrapped.set_thinking_enabled(True)
        wrapped.generate("hi")
        self.assertEqual(backend.generate.call_args.kwargs["think"], "high")

    def test_streaming_also_receives_model_native_effort(self):
        from model.ollama import OllamaBrain

        backend = Mock(spec=OllamaBrain)
        backend.think_value_for_effort.side_effect = lambda effort: effort
        wrapped = EffortAwareBrain(backend)
        wrapped.set_model_capabilities(capabilities(("low", "medium", "high")))
        wrapped.set_effort("low")
        wrapped.set_thinking_enabled(True)
        wrapped.generate_stream("hi", lambda _token: None)
        self.assertEqual(backend.generate_stream.call_args.kwargs["think"], "low")


if __name__ == "__main__":
    unittest.main()
