import json
import unittest

from agent.tool_loop import ToolCallingLoop
from tools.registry import ToolRegistry


class ScriptedToolBrain:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def generate_tool_turn(self, *, messages, tools, system_prompt):
        self.calls.append({
            "messages": json.loads(json.dumps(messages)),
            "tools": tools,
            "system_prompt": system_prompt,
        })
        if not self.turns:
            raise AssertionError("Unexpected model turn")
        return self.turns.pop(0)


class Confirmed:
    status = "confirmed"
    message = "The operation was verified."
    evidence = "test evidence"

    @staticmethod
    def confirmed():
        return True


class FakeVerifier:
    def verify(self, name, encoded, result):
        return Confirmed()


class ToolCallingLoopTests(unittest.TestCase):
    def make_registry(self):
        registry = ToolRegistry()
        registry.register(
            "read_note",
            "Read a note from the test workspace.",
            lambda payload: "NOTE CONTENT: " + json.loads(payload)["path"],
            capability="filesystem",
            input_schema={
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string", "minLength": 1}},
                "additionalProperties": False,
            },
        )
        registry.register(
            "write_note",
            "Write a note in the test workspace.",
            lambda payload: "WROTE " + json.loads(payload)["path"] + ": " + json.loads(payload)["content"],
            capability="filesystem",
            input_schema={
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "content": {"type": "string", "minLength": 1},
                },
                "additionalProperties": False,
            },
        )
        return registry

    def test_model_facing_schema_hides_runtime_generated_fields(self):
        from agent.tool_awareness import _schema_summary

        registry = ToolRegistry()
        original_schema = {
            "type": "object",
            "required": ["path", "content", "settings"],
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string", "x-generated": True},
                "settings": {
                    "type": "object",
                    "required": ["mode", "runtime_token"],
                    "properties": {
                        "mode": {"type": "string"},
                        "runtime_token": {"type": "string", "x-generated": True},
                    },
                },
            },
        }
        registry.register(
            "write_auto",
            "Create a file using Nova's generated content.",
            lambda _payload: "written",
            capability="filesystem",
            input_schema=original_schema,
            prepare_input=lambda payload, _context: payload,
        )
        loop = ToolCallingLoop(
            ScriptedToolBrain([]), registry, FakeVerifier(), ["write_auto"]
        )

        exposed = loop._definitions()[0]["function"]["parameters"]
        self.assertEqual(exposed["required"], ["path", "settings"])
        self.assertNotIn("content", exposed["properties"])
        self.assertEqual(exposed["properties"]["settings"]["required"], ["mode"])
        self.assertNotIn("runtime_token", exposed["properties"]["settings"]["properties"])
        self.assertIn("content", original_schema["properties"])
        self.assertEqual(original_schema["required"], ["path", "content", "settings"])
        self.assertEqual(
            _schema_summary({"input_schema": original_schema}),
            "path:string, settings:object",
        )

    def test_vague_build_interest_is_blocked_before_any_model_or_tool_call(self):
        registry = self.make_registry()
        brain = ScriptedToolBrain([])
        executed = []
        loop = ToolCallingLoop(
            brain,
            registry,
            FakeVerifier(),
            ["read_note", "write_note"],
            status=lambda event: executed.append(event),
        )

        answer = loop.run(
            "ok, i am bored and i want to build something small",
            system_prompt="Nova test",
        )

        self.assertIn("i am bored and i want to build something small", answer)
        self.assertIn("What specifically should I build?", answer)
        self.assertEqual(brain.calls, [])
        self.assertEqual(loop.last_run_state["status"], "clarification_required")
        self.assertEqual(loop.last_run_state["tools_executed"], 0)
        self.assertTrue(any("Clarification required" in event for event in executed))

    def test_empty_model_turn_is_recovered_before_tool_execution(self):
        registry = self.make_registry()
        brain = ScriptedToolBrain([
            {"content": "", "thinking": "I should inspect the project.", "tool_calls": []},
            {"content": "", "tool_calls": [{
                "id": "call_read_after_recovery",
                "type": "function",
                "function": {"name": "read_note", "arguments": {"path": "README.md"}},
            }]},
            {"content": "I inspected README.md and can explain the project structure.", "tool_calls": []},
        ])
        statuses = []
        loop = ToolCallingLoop(
            brain, registry, FakeVerifier(), ["read_note"], status=statuses.append,
        )

        answer = loop.run(
            "Inspect this project and explain its architecture. Do not modify any files.",
            system_prompt="Nova test",
        )

        self.assertIn("I inspected README.md", answer)
        self.assertEqual(len(brain.calls), 3)
        self.assertFalse(any(
            item.get("role") == "assistant" and not item.get("content")
            for item in brain.calls[1]["messages"]
        ))
        self.assertIn("MODEL_EMPTY_TURN_RECOVERY:1/2", statuses)
        self.assertTrue(any(item.get("role") == "tool" for item in brain.calls[2]["messages"]))

    def test_repeated_empty_model_turn_returns_recoverable_user_error(self):
        registry = self.make_registry()
        brain = ScriptedToolBrain([
            {"content": "", "thinking": "private thought only", "tool_calls": []},
            {"content": "", "thinking": "another private thought", "tool_calls": []},
            {"content": "", "tool_calls": []},
        ])
        loop = ToolCallingLoop(brain, registry, FakeVerifier(), ["read_note"])

        answer = loop.run("Inspect this project.", system_prompt="Nova test")

        self.assertIn("couldn't get a complete response", answer)
        self.assertEqual(loop.last_run_state["status"], "model_empty_response")
        self.assertEqual(loop.last_run_state["tools_executed"], 0)
        self.assertEqual(len(brain.calls), 3)

    def test_model_drives_read_then_write_then_final_answer(self):
        registry = self.make_registry()
        brain = ScriptedToolBrain([
            {
                "content": "",
                "thinking": "I should inspect the note before deciding what to change.",
                "tool_calls": [{
                    "id": "call_read",
                    "type": "function",
                    "function": {
                        "name": "read_note",
                        "arguments": '{"path":"todo.txt"}',
                    },
                }],
            },
            {
                "content": "",
                "tool_calls": [{
                    "id": "call_write",
                    "type": "function",
                    "function": {
                        "name": "write_note",
                        "arguments": {"path": "todo.txt", "content": "updated"},
                    },
                }],
            },
            {
                "content": "",
                "tool_calls": [{
                    "id": "call_read_again",
                    "type": "function",
                    "function": {
                        "name": "read_note",
                        "arguments": {"path": "todo.txt"},
                    },
                }],
            },
            {"content": "The note was updated and verified.", "tool_calls": []},
        ])
        verified = []
        loop = ToolCallingLoop(
            brain, registry, FakeVerifier(), ["read_note", "write_note"],
            on_result=lambda *args: verified.append(args[0]),
        )

        answer = loop.run("Inspect and update todo.txt", system_prompt="Nova test")

        self.assertEqual(answer, "The note was updated and verified.")
        self.assertEqual(verified, ["read_note", "write_note", "read_note"])
        self.assertEqual(len(brain.calls), 4)
        second_messages = brain.calls[1]["messages"]
        self.assertEqual(second_messages[-2]["thinking"], "I should inspect the note before deciding what to change.")
        self.assertEqual(second_messages[-1]["role"], "tool")
        self.assertIn("NOTE CONTENT", second_messages[-1]["content"])
        third_messages = brain.calls[2]["messages"]
        self.assertEqual(third_messages[-1]["role"], "tool")
        self.assertIn("WROTE todo.txt", third_messages[-1]["content"])
        fourth_messages = brain.calls[3]["messages"]
        self.assertEqual(fourth_messages[-1]["role"], "tool")
        self.assertIn("NOTE CONTENT", fourth_messages[-1]["content"])

    def test_provider_history_drops_tool_use_blocks_beyond_per_turn_limit(self):
        registry = self.make_registry()
        calls = [
            {
                "id": f"toolu_{index}",
                "type": "function",
                "function": {
                    "name": "read_note",
                    "arguments": json.dumps({"path": f"note-{index}.txt"}),
                },
            }
            for index in range(7)
        ]
        provider_content = [
            {"type": "text", "text": "I will inspect these notes."},
            *[
                {
                    "type": "tool_use",
                    "id": f"toolu_{index}",
                    "name": "read_note",
                    "input": {"path": f"note-{index}.txt"},
                }
                for index in range(7)
            ],
        ]
        brain = ScriptedToolBrain([
            {
                "content": "I will inspect these notes.",
                "tool_calls": calls,
                "provider_content": provider_content,
            },
            {"content": "The six permitted notes were inspected.", "tool_calls": []},
        ])
        loop = ToolCallingLoop(brain, registry, FakeVerifier(), ["read_note"])

        answer = loop.run("Read the requested notes", system_prompt="Nova test")

        self.assertEqual(answer, "The six permitted notes were inspected.")
        replayed = brain.calls[1]["messages"]
        assistant = next(message for message in replayed if message.get("role") == "assistant")
        replayed_tool_ids = [
            block["id"] for block in assistant["provider_content"]
            if block.get("type") == "tool_use"
        ]
        self.assertEqual(replayed_tool_ids, [f"toolu_{index}" for index in range(6)])
        tool_result_ids = [
            message["tool_call_id"] for message in replayed if message.get("role") == "tool"
        ]
        self.assertEqual(tool_result_ids, replayed_tool_ids)
        last_result = json.loads(replayed[-1]["content"])
        self.assertIn("1 additional tool call", last_result["notice"])

    def test_malformed_arguments_are_returned_for_model_recovery(self):
        registry = self.make_registry()
        executed = []
        registry.tools["read_note"]["function"] = lambda payload: executed.append(payload) or "read"
        brain = ScriptedToolBrain([
            {
                "content": "",
                "tool_calls": [{
                    "id": "call_malformed",
                    "type": "function",
                    "function": {"name": "read_note", "arguments": "{"},
                }],
            },
            # A fixable failure is sent back once for another attempt; the model
            # then confirms it cannot proceed and that answer is accepted.
            {"content": "The tool arguments were malformed, so nothing was read.", "tool_calls": []},
            {"content": "The tool arguments were malformed, so nothing was read.", "tool_calls": []},
        ])
        loop = ToolCallingLoop(brain, registry, FakeVerifier(), ["read_note"])
        answer = loop.run("Read a note", system_prompt="Nova test")
        self.assertEqual(executed, [])
        self.assertIn("not valid JSON", brain.calls[1]["messages"][-1]["content"])
        self.assertIn("nothing was read", answer)

    def test_disabled_tool_is_not_executed(self):
        registry = self.make_registry()
        executed = []
        registry.register(
            "unsafe_test",
            "A test-only tool that must not run when disabled.",
            lambda payload: executed.append(payload) or "unexpected",
            capability="disabled",
            input_schema={"type": "object", "properties": {}},
        )
        brain = ScriptedToolBrain([
            {
                "content": "",
                "tool_calls": [{
                    "id": "call_disabled",
                    "type": "function",
                    "function": {"name": "unsafe_test", "arguments": "{}"},
                }],
            },
            {"content": "I could not use that disabled tool.", "tool_calls": []},
        ])
        loop = ToolCallingLoop(brain, registry, FakeVerifier(), ["read_note"])
        answer = loop.run("Use the disabled tool", system_prompt="Nova test")
        self.assertEqual(executed, [])
        self.assertIn("disabled", brain.calls[1]["messages"][-1]["content"])
        self.assertEqual(answer, "I could not use that disabled tool.")

    def test_invalid_arguments_are_returned_to_model_without_execution(self):
        registry = self.make_registry()
        executed = []
        registry.tools["read_note"]["function"] = lambda payload: executed.append(payload) or "read"
        brain = ScriptedToolBrain([
            {
                "content": "",
                "tool_calls": [{
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "read_note", "arguments": '{"wrong":"x"}'},
                }],
            },
            {"content": "I need a valid path before reading.", "tool_calls": []},
            {"content": "I need a valid path before reading.", "tool_calls": []},
        ])
        loop = ToolCallingLoop(brain, registry, FakeVerifier(), ["read_note"])
        answer = loop.run("Read a note", system_prompt="Nova test")
        self.assertEqual(executed, [])
        self.assertIn("validation failed", brain.calls[1]["messages"][-1]["content"].lower())
        self.assertIn("valid path", answer)


if __name__ == "__main__":
    unittest.main()
