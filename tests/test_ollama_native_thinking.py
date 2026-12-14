import unittest
from unittest.mock import patch

from model.ollama import OllamaBrain


class Message:
    def __init__(self, *, thinking="", thinking_summary="", content="", tool_calls=None):
        self.thinking = thinking
        self.thinking_summary = thinking_summary
        self.content = content
        self.tool_calls = tool_calls or []


class Chunk:
    def __init__(self, message, *, done=False, done_reason=None):
        self.message = message
        self.done = done
        self.done_reason = done_reason


class OllamaNativeThinkingTests(unittest.TestCase):
    def test_gemma4_thinking_token_is_added_to_system_turn_when_enabled(self):
        brain = OllamaBrain(model="gemma4:latest")
        self.assertTrue(brain._thinking_system_prompt("Nova system prompt", True).startswith("<|think|>\n"))
        self.assertEqual(brain._thinking_system_prompt("Nova system prompt", False), "Nova system prompt")

    def test_non_gemma_models_do_not_receive_gemma_control_token(self):
        brain = OllamaBrain(model="qwen3:8b")
        self.assertEqual(brain._thinking_system_prompt("Nova system prompt", True), "Nova system prompt")

    def test_empty_capability_override_falls_back_to_fresh_probe(self):
        brain = OllamaBrain(model="model-a")
        brain.set_model_capabilities({})
        with patch("model.ollama.ollama.show", return_value={
            "thinking": {"values": [False, True], "default": True},
            "capabilities": ["completion", "thinking"],
        }) as show:
            self.assertTrue(brain.supports_thinking())
            show.assert_called_once_with("model-a")

    def test_failed_capability_override_is_not_cached(self):
        brain = OllamaBrain(model="model-a")
        brain.set_model_capabilities({"probe_error": "temporary failure"})
        with patch("model.ollama.ollama.show", return_value={
            "thinking": {"values": [False, True], "default": True},
            "capabilities": ["completion", "thinking"],
        }) as show:
            self.assertTrue(brain.supports_thinking())
            show.assert_called_once_with("model-a")

    def test_switching_models_clears_previous_capability_override_and_probe_cache(self):
        brain = OllamaBrain(model="model-a")
        brain.set_model_capabilities({
            "supports_thinking": False,
            "effort_levels": (),
            "source": "desktop-probe",
        })
        brain.model = "model-b"
        with patch("model.ollama.ollama.show", return_value={
            "thinking": {"values": [False, True], "default": True},
            "capabilities": ["completion", "thinking"],
        }) as show:
            self.assertTrue(brain.supports_thinking())
            show.assert_called_once_with("model-b")

    def test_detects_thinking_from_ollama_show_metadata(self):
        brain = OllamaBrain(model="gemma4:latest")
        with patch("model.ollama.ollama.show", return_value={
            "thinking": {"values": [False, True], "default": True},
            "capabilities": ["completion", "thinking"],
        }) as show:
            self.assertTrue(brain.supports_thinking())
            self.assertTrue(brain.supports_thinking())
            show.assert_called_once_with("gemma4:latest")

    def test_raw_show_fallback_preserves_thinking_metadata_missing_from_sdk_model(self):
        import json

        class LegacyShowResponse:
            capabilities = ["completion", "thinking"]

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "thinking": {"values": ["low", "medium", "high"], "default": "medium"},
                    "capabilities": ["completion", "thinking"],
                }).encode("utf-8")

        brain = OllamaBrain(model="gemma4:latest")
        with (
            patch("model.ollama.ollama.show", return_value=LegacyShowResponse()),
            patch("urllib.request.urlopen", return_value=FakeResponse()) as urlopen,
        ):
            capabilities = brain.get_model_capabilities()

        self.assertEqual(capabilities["effort_levels"], ("low", "medium", "high"))
        self.assertEqual(capabilities["default_effort"], "medium")
        request = urlopen.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/api/show"))
        self.assertEqual(json.loads(request.data), {"model": "gemma4:latest"})

    def test_does_not_enable_thinking_for_models_without_support(self):
        brain = OllamaBrain(model="plain-model")
        with patch("model.ollama.ollama.show", return_value={
            "thinking": {"values": [False], "default": False},
            "capabilities": ["completion"],
        }):
            self.assertFalse(brain.supports_thinking())

    def test_standard_stream_inserts_gemma4_control_token_in_system_message(self):
        brain = OllamaBrain(model="gemma4:latest")
        chunks = [Chunk(Message(content="Answer."))]
        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False, True], "default": True},
                "capabilities": ["completion", "thinking"],
            }),
            patch("model.ollama.ollama.chat", return_value=iter(chunks)) as chat,
        ):
            brain.generate_stream("hi", lambda _token: None, system_prompt="Nova", think=True)
        self.assertTrue(chat.call_args.kwargs["messages"][0]["content"].startswith("<|think|>\n"))

    def test_standard_stream_forwards_native_thought_callback(self):
        brain = OllamaBrain(model="gemma4:latest")
        chunks = [
            Chunk(Message(thinking="PRIVATE INTERNAL TRACE", thinking_summary="The model is checking the request.")),
            Chunk(Message(content="Final answer.")),
        ]
        thoughts = []
        answers = []
        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False, True], "default": True},
                "capabilities": ["completion", "thinking"],
            }),
            patch("model.ollama.ollama.chat", return_value=iter(chunks)),
        ):
            result = brain.generate_stream(
                "hello", answers.append, system_prompt="Nova",
                on_thought_delta=thoughts.append,
            )
        self.assertEqual(result, "Final answer.")
        self.assertEqual(answers, ["Final answer."])
        self.assertEqual(thoughts, ["The model is checking the request."])

    def test_standard_stream_does_not_invent_summary_when_provider_omits_it(self):
        """Raw native thinking stays private; no second model call is made."""
        brain = OllamaBrain(model="gemma4:latest")
        chunks = [
            Chunk(Message(thinking="PRIVATE TRACE A")),
            Chunk(Message(thinking="PRIVATE TRACE B")),
            Chunk(Message(content="Hi there!")),
        ]
        thoughts = []
        answers = []
        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False, True], "default": True},
                "capabilities": ["completion", "thinking"],
            }),
            patch("model.ollama.ollama.chat", return_value=iter(chunks)) as chat,
            patch.object(brain, "generate", side_effect=AssertionError("extra inference")),
        ):
            result = brain.generate_stream(
                "hi", answers.append, system_prompt="Nova",
                on_thought_delta=thoughts.append, think=True,
            )
        self.assertIs(chat.call_args.kwargs["think"], True)
        self.assertEqual(
            thoughts,
            [],
            "private native thinking must not be surfaced as a fake summary",
        )
        self.assertNotIn("PRIVATE TRACE", "".join(thoughts))
        self.assertEqual(answers, ["Hi there!"])
        self.assertEqual(result, "Hi there!")


    def test_tool_turn_raw_native_thinking_emits_only_safe_activity_status(self):
        brain = OllamaBrain(model="gemma4:latest")
        chunks = [
            Chunk(Message(thinking="PRIVATE INTERNAL TRACE")),
            Chunk(Message(content="Tool-ready answer.")),
        ]
        statuses = []
        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False, True], "default": True},
                "capabilities": ["completion", "thinking"],
            }),
            patch("model.ollama.ollama.chat", return_value=iter(chunks)),
        ):
            result = brain.generate_tool_turn_stream(
                messages=[{"role": "user", "content": "inspect this"}],
                tools=[],
                on_thought_delta=statuses.append,
            )
        self.assertEqual(
            statuses,
            [],
            "private native thinking must not be surfaced as a fake summary",
        )
        self.assertNotIn("PRIVATE INTERNAL TRACE", "".join(statuses))
        self.assertEqual(result["thinking"], "PRIVATE INTERNAL TRACE")
        self.assertEqual(result["content"], "Tool-ready answer.")

    def test_thinking_only_stream_preserves_finish_reason_without_claiming_answer(self):
        brain = OllamaBrain(model="gemma4:latest")
        chunks = [Chunk(Message(thinking="PRIVATE TRACE ONLY"), done=True, done_reason="stop")]
        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False, True], "default": True},
                "capabilities": ["completion", "thinking"],
            }),
            patch("model.ollama.ollama.chat", return_value=iter(chunks)),
        ):
            result = brain.generate_tool_turn_stream(
                messages=[{"role": "user", "content": "inspect the project"}],
                tools=[],
            )
        self.assertEqual(result["content"], "")
        self.assertEqual(result["tool_calls"], [])
        self.assertEqual(result["thinking"], "PRIVATE TRACE ONLY")
        self.assertEqual(result["finish_reason"], "stop")

    def test_streams_native_thinking_separately_from_answer(self):
        brain = OllamaBrain(model="gemma4:latest")
        chunks = [
            Chunk(Message(thinking="PRIVATE TRACE A", thinking_summary="The model is reviewing the request. ")),
            Chunk(Message(thinking="PRIVATE TRACE B", thinking_summary="A concise greeting is appropriate. ")),
            Chunk(Message(content="Hey! How can I help?")),
        ]
        thought_deltas = []
        answer_deltas = []
        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False, True], "default": True},
                "capabilities": ["completion", "thinking"],
            }),
            patch("model.ollama.ollama.chat", return_value=iter(chunks)) as chat,
        ):
            result = brain.generate_tool_turn_stream(
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                system_prompt="Nova",
                on_token=answer_deltas.append,
                on_thought_delta=thought_deltas.append,
            )

        self.assertTrue(chat.call_args.kwargs["think"])
        self.assertEqual(
            thought_deltas,
            ["The model is reviewing the request. ", "A concise greeting is appropriate. "],
        )
        self.assertEqual(answer_deltas, ["Hey! How can I help?"])
        self.assertEqual(
            result["thinking"],
            "PRIVATE TRACE APRIVATE TRACE B",
        )
        self.assertEqual(
            result["reasoning_summary"],
            "The model is reviewing the request. A concise greeting is appropriate. ",
        )
        self.assertNotIn("PRIVATE TRACE", "".join(thought_deltas))
        self.assertEqual(result["content"], "Hey! How can I help?")


    def test_generate_stream_retries_without_think_when_server_rejects_it(self):
        """A non-reasoning model rejects think=; generate_stream retries without it.

        The core forces think=True when the user turns Think on (so models that
        can reason but don't advertise it still produce thinking). A genuinely
        non-reasoning model answers think= with an error mentioning think +
        "not supported"; generate_stream must retry once WITHOUT think= so the
        answer still streams instead of erroring out.
        """
        brain = OllamaBrain(model="plain-model")
        chunks = [Chunk(Message(content="Final answer."))]
        answers = []
        calls = []

        def fake_chat(**kwargs):
            calls.append(dict(kwargs))
            if kwargs.get("think"):
                raise RuntimeError("think is not supported by this model")
            return iter(chunks)

        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False], "default": False},
                "capabilities": ["completion"],
            }),
            patch("model.ollama.ollama.chat", side_effect=fake_chat),
        ):
            result = brain.generate_stream(
                "hi", answers.append, system_prompt="Nova", think=True,
            )
        # First call carried think=True and was rejected; retry dropped think=.
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0]["think"], True)
        self.assertNotIn("think", calls[1])
        self.assertEqual(answers, ["Final answer."])
        self.assertEqual(result, "Final answer.")


    def test_tool_turn_does_not_invent_summary_when_provider_omits_it(self):
        """Private native traces are retained internally but never summarized."""
        brain = OllamaBrain(model="gemma4:latest")
        chunks = [
            Chunk(Message(thinking="PRIVATE TRACE A")),
            Chunk(Message(thinking="PRIVATE TRACE B")),
            Chunk(Message(tool_calls=[{"function": {"name": "list_files", "arguments": {}}}])),
        ]
        thoughts = []
        with (
            patch("model.ollama.ollama.show", return_value={
                "thinking": {"values": [False, True], "default": True},
                "capabilities": ["completion", "thinking"],
            }),
            patch("model.ollama.ollama.chat", return_value=iter(chunks)) as chat,
            patch.object(brain, "generate", side_effect=AssertionError("extra inference")),
        ):
            result = brain.generate_tool_turn_stream(
                [{"role": "user", "content": "look around"}], [],
                think=True, on_thought_delta=thoughts.append,
            )
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(
            thoughts,
            [],
            "private native thinking must not be surfaced as a fake summary",
        )
        self.assertNotIn("PRIVATE TRACE", "".join(thoughts))
        self.assertEqual(result["thinking"], "PRIVATE TRACE APRIVATE TRACE B")
        self.assertEqual(result["reasoning_summary"], "")
        self.assertEqual(len(result["tool_calls"]), 1)

    def test_tool_turn_retries_without_think_when_server_rejects_it(self):
        brain = OllamaBrain(model="plain-model")
        answers = []
        calls = []

        def fake_chat(**kwargs):
            calls.append(dict(kwargs))
            if kwargs.get("think"):
                raise RuntimeError("think is not supported by this model")
            return iter([Chunk(Message(content="Plain answer."))])

        with (
            patch("model.ollama.ollama.show", return_value={"capabilities": ["completion"]}),
            patch("model.ollama.ollama.chat", side_effect=fake_chat),
        ):
            result = brain.generate_tool_turn_stream(
                [{"role": "user", "content": "hi"}], [], think=True, on_token=answers.append,
            )
        self.assertEqual(len(calls), 2)
        self.assertNotIn("think", calls[1])
        self.assertEqual(answers, ["Plain answer."])
        self.assertEqual(result["content"], "Plain answer.")


    def test_tool_turns_request_an_explicit_context_window(self):
        """Without num_ctx Ollama truncates the oldest prompt text (the user's request)."""
        import os
        brain = OllamaBrain(model="plain-model")
        seen = []

        def fake_chat(**kwargs):
            seen.append(kwargs["options"])
            return iter([Chunk(Message(content="ok"))])

        with (
            patch("model.ollama.ollama.show", return_value={"capabilities": ["completion"]}),
            patch("model.ollama.ollama.chat", side_effect=fake_chat),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("NOVA_TOOL_NUM_CTX", None)
            os.environ.pop("NOVA_NUM_CTX", None)
            brain.generate_tool_turn_stream([{"role": "user", "content": "hi"}], [])
            self.assertEqual(seen[-1]["num_ctx"], 16384)
            self.assertEqual(brain.context_window_tokens, 16384)
            os.environ["NOVA_TOOL_NUM_CTX"] = "32768"
            brain.generate_tool_turn_stream([{"role": "user", "content": "hi"}], [])
            self.assertEqual(seen[-1]["num_ctx"], 32768)
            # Per-turn options cannot change the shared runner context.
            brain.generate_tool_turn_stream([{"role": "user", "content": "hi"}], [], options={"num_ctx": 9000})
            self.assertEqual(seen[-1]["num_ctx"], 32768)


if __name__ == "__main__":
    unittest.main()
