"""Boundary and failure-mode regression tests for Nova's native tool loop."""

import json
import unittest

from agent.tool_loop import ToolCallingLoop, ToolLoopError
from tools.registry import ToolRegistry


class ScriptedBrain:
    def __init__(self, turns):
        self.turns = list(turns)
        self.messages_seen = []

    def generate_tool_turn(self, *, messages, tools, system_prompt):
        self.messages_seen.append(json.loads(json.dumps(messages)))
        if not self.turns:
            raise AssertionError("Unexpected model turn")
        return self.turns.pop(0)


class Verification:
    def __init__(self, status):
        self.status = status
        self.message = f"verification: {status}"
        self.evidence = "test fixture"

    def confirmed(self):
        return self.status == "confirmed"


class ConfirmingVerifier:
    def verify(self, _name, _encoded, result):
        return Verification("confirmed")


class UnverifiableVerifier:
    def verify(self, _name, _encoded, _result):
        return Verification("unverifiable")


def tool_call(name, arguments=None, call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments or {}},
    }


def register(registry, name, fn):
    registry.register(
        name,
        f"Test tool {name}",
        fn,
        capability="test",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    )


class ToolLoopBoundaryTests(unittest.TestCase):
    def test_unverifiable_search_does_not_satisfy_research_goal(self):
        registry = ToolRegistry()
        registry.register(
            "web_search",
            "Search the public web.",
            lambda _payload: "A page was returned",
            capability="test",
            input_schema={
                "type": "object",
                "required": ["query"],
                "properties": {"query": {"type": "string"}},
                "additionalProperties": False,
            },
        )
        repeated_answer = "I found the requested research results."
        brain = ScriptedBrain([
            {"content": "", "tool_calls": [tool_call("web_search", {"query": "Nova"})]},
            {"content": repeated_answer, "tool_calls": []},
            {"content": repeated_answer, "tool_calls": []},
        ])
        loop = ToolCallingLoop(
            brain, registry, UnverifiableVerifier(), {"web_search"}, max_continuations=1,
        )

        answer = loop.run("Search the web for Nova", system_prompt="test")

        search_result = json.loads(brain.messages_seen[1][-1]["content"])
        self.assertTrue(search_result["ok"])
        self.assertEqual(search_result["verification"], "unverifiable")
        self.assertIn("not complete", answer.lower())
        self.assertFalse(loop.last_run_state["completed"])
        self.assertEqual(loop.last_run_state["status"], "needs_attention")
        self.assertIn("not finished yet", brain.messages_seen[2][-1]["content"].lower())

    def test_tool_exception_is_reported_and_model_can_recover_with_another_tool(self):
        registry = ToolRegistry()

        def fail(_payload):
            raise RuntimeError("simulated tool crash")

        register(registry, "unstable_tool", fail)
        register(registry, "fallback_tool", lambda _payload: "recovered output")
        brain = ScriptedBrain([
            {"content": "", "tool_calls": [tool_call("unstable_tool")]},
            {"content": "", "tool_calls": [tool_call("fallback_tool", call_id="call-2")]},
            {"content": "Recovered successfully.", "tool_calls": []},
        ])
        loop = ToolCallingLoop(
            brain, registry, ConfirmingVerifier(), {"unstable_tool", "fallback_tool"},
        )

        answer = loop.run("Run the available operation", system_prompt="test")

        self.assertEqual(answer, "Recovered successfully.")
        failed_message = brain.messages_seen[1][-1]
        failed_payload = json.loads(failed_message["content"])
        self.assertFalse(failed_payload["ok"])
        self.assertIn("simulated tool crash", failed_payload["error"])
        recovered_message = brain.messages_seen[2][-1]
        self.assertIn("recovered output", recovered_message["content"])

    def test_oversized_tool_output_is_bounded_before_next_model_turn(self):
        registry = ToolRegistry()
        register(registry, "read_large", lambda _payload: "x" * (ToolCallingLoop.MAX_RESULT_CHARS + 5000))
        brain = ScriptedBrain([
            {"content": "", "tool_calls": [tool_call("read_large")]},
            {"content": "The result was safely bounded.", "tool_calls": []},
        ])
        loop = ToolCallingLoop(brain, registry, ConfirmingVerifier(), {"read_large"})

        answer = loop.run("Read the large resource", system_prompt="test")

        self.assertEqual(answer, "The result was safely bounded.")
        tool_payload = json.loads(brain.messages_seen[1][-1]["content"])
        self.assertTrue(tool_payload["output"].startswith("x" * 100))
        self.assertIn("Tool output truncated", tool_payload["output"])
        self.assertLessEqual(len(tool_payload["output"]), ToolCallingLoop.MAX_RESULT_CHARS + 160)

    def test_non_dictionary_provider_response_fails_explicitly(self):
        registry = ToolRegistry()
        register(registry, "safe_tool", lambda _payload: "must not execute")
        brain = ScriptedBrain([None])
        loop = ToolCallingLoop(brain, registry, ConfirmingVerifier(), {"safe_tool"})

        with self.assertRaisesRegex(ToolLoopError, "invalid tool-call response"):
            loop.run("Do a task", system_prompt="test")


    def test_context_meter_excludes_fixed_system_and_tool_prompt_overhead(self):
        registry = ToolRegistry()
        register(registry, "safe_tool", lambda _payload: "ok")
        brain = ScriptedBrain([{"content": "Hello.", "tool_calls": []}])
        statuses = []
        loop = ToolCallingLoop(
            brain, registry, ConfirmingVerifier(), {"safe_tool"},
            status=statuses.append, context_window_tokens=16384,
        )

        self.assertEqual(loop.run("Hi", system_prompt="A large but fixed system prompt"), "Hello.")

        usage = next(item for item in statuses if item.startswith("CONTEXT_USAGE:"))
        _, used, available = usage.split(":")
        self.assertGreater(int(available), 10000)
        self.assertLess(int(used), 20)
        self.assertLess(int(used) * 100 / int(available), 1)

    def test_context_budget_full_stops_before_model_call(self):
        registry = ToolRegistry()
        register(registry, "safe_tool", lambda _payload: "ok")
        brain = ScriptedBrain([])
        statuses = []
        loop = ToolCallingLoop(
            brain, registry, ConfirmingVerifier(), {"safe_tool"},
            status=statuses.append, context_window_tokens=4096,
        )

        answer = loop.run("x" * 10000, system_prompt="test")

        self.assertIn("context limit", answer.lower())
        self.assertEqual(brain.messages_seen, [])
        self.assertEqual(loop.last_run_state["status"], "context_full")
        self.assertTrue(loop.last_run_state["context_full"])
        self.assertIn("CONTEXT_FULL", statuses)
        usage = next(item for item in statuses if item.startswith("CONTEXT_USAGE:"))
        _, used, limit = usage.split(":")
        self.assertGreaterEqual(int(used), int(limit))


if __name__ == "__main__":
    unittest.main()
