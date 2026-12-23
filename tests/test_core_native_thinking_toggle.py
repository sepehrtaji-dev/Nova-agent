import unittest

from agent.core import NovaCore


class NativeThinkingBrain:
    """A brain that streams an answer but emits no native thinking."""

    def __init__(self):
        self.calls = []
        self.kwargs_received = None

    def generate_stream(self, prompt, on_token, system_prompt=None, **kwargs):
        self.calls.append(prompt)
        self.kwargs_received = kwargs
        on_token("final ")
        on_token("answer")
        return "final answer"


class InterleavedReasoningBrain:
    """A reasoning model that emits thinking tokens interleaved with content."""

    def supports_thinking(self):
        return True

    def __init__(self):
        self.calls = []

    def generate_stream(self, prompt, on_token, system_prompt=None,
                        on_thought_delta=None, **kwargs):
        self.calls.append({"has_thought_cb": callable(on_thought_delta)})
        if callable(on_thought_delta):
            on_thought_delta("Planning ")
            on_thought_delta("a concise ")
            on_thought_delta("reply.")
        on_token("final answer")
        return "final answer"


class ThinkingOnlyBrain:
    """A reasoning model that answers entirely in its thinking channel."""

    def supports_thinking(self):
        return True

    def __init__(self):
        self.calls = []

    def generate_stream(self, prompt, on_token, system_prompt=None,
                        on_thought_delta=None, **kwargs):
        self.calls.append({"has_thought_cb": callable(on_thought_delta)})
        if callable(on_thought_delta):
            on_thought_delta("Greeting the user warmly.")
        return ""


class StrictSignatureBrain:
    """A brain whose generate_stream rejects on_thought_delta (no **kwargs)."""

    def __init__(self):
        self.calls = []

    def generate_stream(self, prompt, on_token, system_prompt=None):
        self.calls.append(prompt)
        on_token("final answer")
        return "final answer"


class NativeReasoningBrain:
    """A reasoning model that advertises a thinking channel.

    think_value_for_effort resolves a think= value, so the core passes think=
    and routes on_thought_delta; the model's own thinking is shown live while
    the answer streams.
    """

    def __init__(self):
        self.calls = []

    def supports_thinking(self):
        return True

    def think_value_for_effort(self, effort="medium"):
        return True

    def generate_stream(self, prompt, on_token, system_prompt=None,
                        on_thought_delta=None, think=None, **kwargs):
        self.calls.append({
            "think": think,
            "has_thought_cb": callable(on_thought_delta),
        })
        if callable(on_thought_delta):
            on_thought_delta("Considering the greeting.")
        on_token("Hello! ")
        on_token("I'm well.")
        return "Hello! I'm well."


class UnadvertisedReasoningBrain:
    """A model that lacks provider capability metadata must remain disabled."""

    def __init__(self):
        self.calls = []

    def think_value_for_effort(self, effort="medium"):
        return None

    def generate_stream(self, prompt, on_token, system_prompt=None,
                        on_thought_delta=None, think=None, **kwargs):
        self.calls.append({"think": think, "has_thought_cb": callable(on_thought_delta)})
        if callable(on_thought_delta):
            on_thought_delta("Reasoning without advertisement.")
        on_token("answer")
        return "answer"


class CoreNativeThinkingToggleTests(unittest.TestCase):
    def make_core(self, brain, enabled):
        core = NovaCore.__new__(NovaCore)
        core.brain = brain
        events = []
        core.status_callback = events.append
        core.thinking_enabled = enabled
        return core, events

    def test_disabled_streams_answer_only(self):
        core, events = self.make_core(NativeThinkingBrain(), False)
        answer = core._generate_with_native_thinking("hello", "Nova")
        self.assertEqual(answer, "final answer")
        self.assertEqual(core.brain.calls, ["hello"])
        self.assertEqual(events, [
            "MODEL_ANSWER_DELTA:final ",
            "MODEL_ANSWER_DELTA:answer",
        ])

    def test_enabled_request_is_ignored_when_model_does_not_advertise_thinking(self):
        # A checked UI state must not force a thinking parameter or callback onto
        # a model whose capability is unknown.
        core, events = self.make_core(NativeThinkingBrain(), True)
        answer = core._generate_with_native_thinking("hello", "Nova")
        self.assertEqual(answer, "final answer")
        self.assertEqual(core.brain.calls, ["hello"])
        self.assertNotIn("on_thought_delta", core.brain.kwargs_received)
        self.assertFalse(core.thinking_enabled)
        self.assertEqual(events, [
            "MODEL_ANSWER_DELTA:final ",
            "MODEL_ANSWER_DELTA:answer",
        ])


class NativeThinkingStreamTests(unittest.TestCase):
    """Think mode routes the model's native thinking to the panel live during the answer."""

    def make_core(self, brain):
        core = NovaCore.__new__(NovaCore)
        core.brain = brain
        events = []
        core.status_callback = events.append
        core.thinking_enabled = True
        return core, events

    def test_thinking_streams_live_token_by_token(self):
        core, events = self.make_core(InterleavedReasoningBrain())
        answer = core._generate_with_native_thinking("hello", "Nova")
        self.assertEqual(answer, "final answer")
        # One START, one DELTA per thinking token, then the answer, then END.
        # The panel fills live and the UI is never idle — there is no separate
        # blocking generation before the answer (the freeze the user saw).
        self.assertEqual(events, [
            "MODEL_THOUGHT_START",
            "MODEL_THOUGHT_DELTA:Planning ",
            "MODEL_THOUGHT_DELTA:a concise ",
            "MODEL_THOUGHT_DELTA:reply.",
            "MODEL_ANSWER_DELTA:final answer",
            "MODEL_THOUGHT_END",
        ])

    def test_thinking_only_model_still_fills_the_panel(self):
        # A reasoning model that answers entirely in its thinking channel (empty
        # content stream) must still fill the panel — this is the "empty panel"
        # bug the user reported for gemma4.
        core, events = self.make_core(ThinkingOnlyBrain())
        answer = core._generate_with_native_thinking("hello", "Nova")
        self.assertEqual(answer, "")
        self.assertEqual(events, [
            "MODEL_THOUGHT_START",
            "MODEL_THOUGHT_DELTA:Greeting the user warmly.",
            "MODEL_THOUGHT_END",
        ])

    def test_strict_brain_retries_without_on_thought_delta(self):
        core, events = self.make_core(StrictSignatureBrain())
        answer = core._generate_with_native_thinking("hello", "Nova")
        self.assertEqual(answer, "final answer")
        # The first call raised TypeError (on_thought_delta rejected); the retry
        # without it still streams the answer.
        self.assertEqual(events, ["MODEL_ANSWER_DELTA:final answer"])

    def test_native_thinking_streams_live_during_answer_and_passes_think(self):
        core, events = self.make_core(NativeReasoningBrain())
        answer = core._generate_with_native_thinking("hello", "Nova")
        self.assertEqual(answer, "Hello! I'm well.")
        # Only ONE generation (the answer) — no separate approach summary, so
        # there is no second blocking generation to freeze the UI.
        self.assertEqual(len(core.brain.calls), 1)
        self.assertTrue(core.brain.calls[0]["has_thought_cb"])
        self.assertIs(core.brain.calls[0]["think"], True)
        # The model's native thinking is routed to the panel LIVE, interleaved
        # with the streamed answer — not buffered, not dropped.
        self.assertEqual(events, [
            "MODEL_THOUGHT_START",
            "MODEL_THOUGHT_DELTA:Considering the greeting.",
            "MODEL_ANSWER_DELTA:Hello! ",
            "MODEL_ANSWER_DELTA:I'm well.",
            "MODEL_THOUGHT_END",
        ])

    def test_unadvertised_reasoning_model_does_not_receive_a_forced_think_flag(self):
        core, events = self.make_core(UnadvertisedReasoningBrain())
        answer = core._generate_with_native_thinking("hello", "Nova")
        self.assertEqual(answer, "answer")
        self.assertEqual(len(core.brain.calls), 1)
        self.assertIsNone(core.brain.calls[0]["think"])
        self.assertFalse(core.brain.calls[0]["has_thought_cb"])
        self.assertEqual(events, ["MODEL_ANSWER_DELTA:answer"])


if __name__ == "__main__":
    unittest.main()
