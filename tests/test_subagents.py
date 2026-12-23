import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from tools.subagents import SubagentTool
from agent.verifier import Verifier


class FakeBrain:
    def __init__(self):
        self.effort = None

    def set_effort(self, value):
        self.effort = value


class FakeCore:
    latest = None

    def __init__(self):
        self.access = {}
        self.brain = FakeBrain()
        self.tools = type("Registry", (), {
            "tools": {"spawn_subagent": object(), "read_file": object()}
        })()
        self.prompt = ""
        self.cancel_event = None
        FakeCore.latest = self

    def get_access(self):
        return dict(self.access)

    def set_access(self, **access):
        self.access = dict(access)

    def ask(self, prompt):
        self.prompt = prompt
        return "child result"


class NeedsAttentionCore(FakeCore):
    def __init__(self):
        super().__init__()
        self.execution_state = {
            "last_run_state": {
                "goal": "Inspect the repository",
                "status": "needs_attention",
                "completed": False,
                "answer": "The child could not verify the requested changes.",
            }
        }


class FailingCore(FakeCore):
    def ask(self, prompt):
        raise RuntimeError("child unavailable")


class ConcurrentCore(FakeCore):
    barrier = None
    children = []
    children_lock = threading.Lock()

    def __init__(self):
        super().__init__()
        with self.children_lock:
            self.children.append(self)

    def ask(self, prompt):
        self.prompt = prompt
        self.barrier.wait(timeout=3)
        return "parallel result"


class SubagentToolTests(unittest.TestCase):
    def setUp(self):
        ConcurrentCore.children = []

    def test_child_gets_only_capabilities_explicitly_approved(self):
        tool = SubagentTool()
        prepared = tool.prepare_input(
            {"task": "Inspect the API design."},
            {
                "parent_access": {"pc": True, "web": False, "github": True},
                "parent_effort": "high",
                "approval_callback": lambda task, caps: {
                    "approved": True,
                    "capabilities": ["pc"],
                },
            },
        )
        with mock.patch("agent.core.NovaCore", FakeCore):
            result = json.loads(tool.run(json.dumps(prepared)))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"], "child result")
        self.assertEqual(FakeCore.latest.access, {
            "pc": True, "web": False, "github": False,
        })
        self.assertNotIn("spawn_subagent", FakeCore.latest.tools.tools)
        self.assertEqual(FakeCore.latest.brain.effort, "high")
        self.assertIn("Inspect the API design.", FakeCore.latest.prompt)

    def test_child_needs_attention_is_not_reported_as_completed(self):
        tool = SubagentTool()
        prepared = tool.prepare_input(
            {"task": "Inspect the repository."},
            {
                "parent_access": {"pc": True},
                "approval_callback": lambda _task, caps: {
                    "approved": True, "capabilities": caps,
                },
            },
        )
        with mock.patch("agent.core.NovaCore", NeedsAttentionCore):
            result = json.loads(tool.run(json.dumps(prepared)))

        self.assertEqual(result["status"], "needs_attention")
        self.assertFalse(result["completed"])
        self.assertEqual(result["run_state"]["status"], "needs_attention")

    def test_verifier_rejects_subagent_result_without_completion(self):
        verifier = Verifier(type("Tools", (), {"tools": {}})())
        result = verifier.verify(
            "spawn_subagent",
            {},
            json.dumps({
                "status": "needs_attention",
                "completed": False,
                "result": "Partial answer",
                "run_state": {"status": "needs_attention"},
            }),
        )
        self.assertEqual(result.status, "failed")
        self.assertFalse(result.confirmed())

    def test_missing_approval_callback_denies_delegation_by_default(self):
        tool = SubagentTool()
        prepared = tool.prepare_input(
            {"task": "Inspect the API design."},
            {"parent_access": {"pc": True}},
        )
        with mock.patch("agent.core.NovaCore") as factory:
            result = json.loads(tool.run(json.dumps(prepared)))
        self.assertEqual(result["status"], "failed")
        self.assertIn("requires explicit user approval", result["error"])
        factory.assert_not_called()

    def test_user_denial_does_not_start_child(self):
        tool = SubagentTool()
        prepared = tool.prepare_input(
            {"task": "Investigate a bug."},
            {
                "parent_access": {"pc": True},
                "approval_callback": lambda *_: {"approved": False, "capabilities": []},
            },
        )
        with mock.patch("agent.core.NovaCore") as factory:
            result = json.loads(tool.run(json.dumps(prepared)))
        self.assertEqual(result["status"], "failed")
        self.assertIn("not approved", result["error"])
        factory.assert_not_called()

    def test_child_failure_returns_tool_result_instead_of_raising(self):
        tool = SubagentTool()
        prepared = tool.prepare_input(
            {"task": "Investigate a bug."},
            {
                "parent_access": {"pc": True},
                "approval_callback": lambda _task, caps: {
                    "approved": True, "capabilities": caps,
                },
            },
        )
        with mock.patch("agent.core.NovaCore", FailingCore):
            result = json.loads(tool.run(json.dumps(prepared)))
        self.assertEqual(result["status"], "failed")
        self.assertIn("child unavailable", result["error"])

    def test_empty_subtask_is_rejected_without_starting_child(self):
        tool = SubagentTool()
        result = json.loads(tool.run(json.dumps({"task": "  "})))
        self.assertEqual(result["status"], "failed")

    def test_same_tool_instance_runs_independent_subagents_concurrently(self):
        tool = SubagentTool()
        ConcurrentCore.barrier = threading.Barrier(2)
        prepared_calls = [
            tool.prepare_input(
                {"task": f"Task {index}"},
                {
                    "parent_access": {"pc": True, "web": index == 0},
                    "cancel_event": threading.Event(),
                    "approval_callback": lambda _task, caps: {
                        "approved": True, "capabilities": caps,
                    },
                },
            )
            for index in range(2)
        ]
        with mock.patch("agent.core.NovaCore", ConcurrentCore):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(
                    lambda item: json.loads(tool.run(json.dumps(item))),
                    prepared_calls,
                ))
        self.assertEqual([item["status"] for item in results], ["completed", "completed"])
        self.assertEqual(len(ConcurrentCore.children), 2)
        self.assertEqual(
            {tuple(sorted(child.access.items())) for child in ConcurrentCore.children},
            {
                (("pc", True), ("web", True)),
                (("pc", True), ("web", False)),
            },
        )

    def test_cancel_event_is_bound_to_its_own_invocation(self):
        tool = SubagentTool()
        first_event, second_event = threading.Event(), threading.Event()
        first = tool.prepare_input(
            {"task": "First task"},
            {
                "parent_access": {},
                "cancel_event": first_event,
                "approval_callback": lambda *_: {"approved": True, "capabilities": []},
            },
        )
        second = tool.prepare_input(
            {"task": "Second task"},
            {
                "parent_access": {},
                "cancel_event": second_event,
                "approval_callback": lambda *_: {"approved": True, "capabilities": []},
            },
        )
        self.assertNotEqual(first["_context_token"], second["_context_token"])
        first_context = tool._contexts[first["_context_token"]]
        second_context = tool._contexts[second["_context_token"]]
        self.assertIs(first_context["cancel_event"], first_event)
        self.assertIs(second_context["cancel_event"], second_event)


if __name__ == "__main__":
    unittest.main()
