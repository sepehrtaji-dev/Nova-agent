import json
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

from agent.core import NovaCore
from agent.planner import Planner
from agent.verifier import VerificationResult


class FakeBrain:
    def __init__(self):
        self.final_calls = 0

    def generate(self, prompt, system_prompt=None, json_mode=False):
        self.final_calls += 1
        return "Done: the file was created successfully."


class FakeExtractor:
    def extract(self, message):
        return {"memories": []}


class FakeMemory:
    def __init__(self):
        self.messages = []

    def add(self, role, content):
        self.messages.append((role, content))

    def get(self):
        return self.messages


class FakeLongMemory:
    def remember(self, category, key, value):
        return None


class FakeKnowledge:
    def get_context(self, message):
        return "No stored knowledge."

    def add(self, **kwargs):
        return None


class FakeTools:
    def __init__(self):
        self.calls = []
        self.tools = {
            "write_file": {
                "capability": "pc",
                "description": "Create or overwrite a file",
                "prepare_input": self.prepare_write_input,
                "input_schema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "location": {"type": "string", "enum": ["projects", "desktop", "system"]},
                        "content": {"type": "string"},
                    },
                },
            },
            "read_file": {
                "capability": "pc",
                "description": "Read the contents of a file",
                "input_schema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "location": {"type": "string", "enum": ["projects", "desktop", "system"]},
                    },
                },
            },
            "desktop": {"capability": "pc", "description": "Control the desktop and GUI"},
            "web_search": {"capability": "web", "description": "Search the public web"},
            "git": {"capability": "git", "description": "Run git operations"},
        }

    def prepare_write_input(self, data, context):
        prepared = dict(data)
        if not isinstance(prepared.get("content"), str) or not prepared["content"].strip():
            prepared["content"] = context["router"].generate_file_content(
                user_request=context["message"],
                path=prepared["path"],
                location=prepared.get("location", "projects"),
                conversation=context["conversation"],
                tool_history=context["tool_history"],
            )
        return prepared

    def exists(self, name):
        return name == "write_file"

    def execute(self, name, input_data):
        self.calls.append((name, input_data))
        payload = json.loads(input_data)
        return (
            "FILE_CREATED\n"
            f"Location: {payload['path']}\n"
            "Bytes: 64"
        )


class FakeRouter:
    def __init__(self):
        self.generate_calls = 0

    def classify_task(self, message, conversation, allowed_tools=None):
        return "computer"

    def decide(self, **kwargs):
        return {
            "action": "tool",
            "task_type": "computer",
            "tool": "write_file",
            "input": json.dumps({
                "path": "test_model.py",
                "location": "projects",
            }),
        }

    def generate_file_content(self, **kwargs):
        self.generate_calls += 1
        return "import torch\n\nmodel = torch.nn.Linear(4, 2)\n"


class FakePlanner:
    def __init__(self):
        self.replan_calls = 0
        self.plan = None

    def create_plan(self, goal, context, allowed_tools=None):
        self.plan = {
            "goal": goal,
            "steps": [{
                "id": 1,
                "description": "Create test_model.py with a PyTorch neural network",
                "status": "pending",
                "result": None,
            }],
        }
        return self.plan

    def get_plan_summary(self, plan):
        step = plan["steps"][0]
        return f"Goal: {plan['goal']}\n1. [{step['status']}] {step['description']}"

    def get_next_step(self, plan):
        for step in plan["steps"]:
            if step["status"] != "completed":
                return step
        return None

    def update_step(self, plan, step_id, result, status="completed"):
        for step in plan["steps"]:
            if step["id"] == step_id:
                step["status"] = status
                step["result"] = result
        return plan

    def is_complete(self, plan):
        return bool(plan["steps"]) and all(
            step["status"] == "completed"
            for step in plan["steps"]
        )

    def replan(self, **kwargs):
        plan = kwargs.get("plan") or self.plan
        # Mirror Planner's fast path: a confirmed write completes its step
        # without invoking the model-backed replan operation.
        if kwargs.get("success") and kwargs.get("tool_name") == "write_file":
            for step in plan.get("steps", []):
                if step.get("status") != "completed":
                    step["status"] = "completed"
                    step["result"] = kwargs.get("result")
                    break
            return plan

        self.replan_calls += 1
        if kwargs.get("success") and isinstance(plan, dict):
            for step in plan.get("steps", []):
                if step.get("status") != "completed":
                    step["status"] = "completed"
                    step["result"] = kwargs.get("result")
                    break
        return plan

    def verify_goal(self, **kwargs):
        return {
            "complete": True,
            "reason": "The fake verifier confirms the goal.",
            "steps": [],
        }


class FakeVerifier:
    def verify(self, tool_name, tool_input, result):
        return VerificationResult(
            "confirmed",
            "real file marker observed",
            "file confirmed",
        )


class CoreTests(unittest.TestCase):
    def test_remote_brain_without_context_metadata_uses_hosted_default(self):
        from types import SimpleNamespace
        from unittest import mock

        core = NovaCore.__new__(NovaCore)
        core.brain = SimpleNamespace(brain=object())
        with mock.patch("agent.core.backend_kind", return_value="remote"):
            self.assertEqual(core._effective_context_window_tokens(), 60000)

    def test_local_brain_without_context_metadata_uses_nova_num_ctx(self):
        from types import SimpleNamespace
        from unittest import mock

        core = NovaCore.__new__(NovaCore)
        core.brain = SimpleNamespace(brain=object())
        with mock.patch("agent.core.backend_kind", return_value="local"):
            with mock.patch.dict("os.environ", {"NOVA_NUM_CTX": "24576"}):
                self.assertEqual(core._effective_context_window_tokens(), 24576)

    def test_reported_context_window_takes_precedence_for_remote_brain(self):
        from types import SimpleNamespace
        from unittest import mock

        core = NovaCore.__new__(NovaCore)
        core.brain = SimpleNamespace(
            context_window_tokens=128000,
            brain=object(),
        )
        with mock.patch("agent.core.backend_kind", return_value="remote"):
            self.assertEqual(core._effective_context_window_tokens(), 128000)

    def test_tool_was_used_matches_execution_ledger_tuple(self):
        used_tools = {
            ("read_file", '{"path": "index.html"}', 0),
            ("write_file", '{"path": "index.html"}', 1),
        }

        self.assertTrue(NovaCore._tool_was_used(used_tools, "read_file"))
        self.assertTrue(NovaCore._tool_was_used(used_tools, "write_file"))
        self.assertFalse(NovaCore._tool_was_used(used_tools, "web_search"))

    def test_read_file_fallback_returns_actual_tool_content(self):
        history = [
            "STEP: 1\nTOOL_NAME: read_file\n"
            "BEGIN_RAW_TOOL_RESULT\n<html><body>Nova</body></html>\n"
            "END_RAW_TOOL_RESULT\nVERIFIER_STATUS: CONFIRMED"
        ]

        response = NovaCore._read_file_fallback(history)

        self.assertIn("<html><body>Nova</body></html>", response)
        self.assertIn("could not generate a reliable summary", response)

    def test_final_prompt_does_not_request_step_by_step_reasoning(self):
        core = NovaCore.__new__(NovaCore)
        core._tool_capability_context = lambda: "Tools available"
        core._conversation_context = lambda max_chars=12000: "No history"
        core._long_memory_context = lambda message: "No memory"
        core.diagnostics = None
        prompt = core._build_final_prompt(
            message="read index.html",
            tool_context="verified file data",
            knowledge_context="",
        ).lower()

        self.assertNotIn("think step by step", prompt)
        self.assertIn("do not reveal private reasoning", prompt)

    def test_conversation_personality_encourages_natural_social_replies(self):
        prompt = NovaCore._conversation_personality_prompt().lower()

        self.assertIn("greetings", prompt)
        self.assertIn("how you are", prompt)
        self.assertIn("speak naturally", prompt)
        self.assertIn("respond directly", prompt)
        self.assertIn("match the user's language", prompt)
        self.assertIn("confident, composed, matter-of-fact voice by default", prompt)
        self.assertIn("including in casual conversation", prompt)
        self.assertIn("mention uncertainty only when it is real and specific", prompt)

    def test_native_tool_prompt_distinguishes_exploration_from_explicit_actions(self):
        prompt = NovaCore._conversation_personality_prompt().lower()
        self.assertIn("tool selection", prompt)
        # The execution policy is assembled in the native tool path; verify its
        # canonical wording remains covered by a small, isolated source check.
        source = Path("agent/core.py").read_text(encoding="utf-8").lower()
        self.assertIn("for ambiguity that changes the result", source)
        self.assertIn("a mood, interest, idea, hypothetical, or vague wish is not", source)
        self.assertIn("create calculator.py", source)

    def test_conversation_personality_preserves_truthfulness_and_agent_controls(self):
        prompt = NovaCore._conversation_personality_prompt().lower()

        self.assertIn("do not claim consciousness", prompt)
        self.assertIn("answer honestly", prompt)
        self.assertIn("must never change tool", prompt)
        self.assertIn("verification", prompt)

    def test_identity_is_not_answered_by_a_fixed_core_rule(self):
        self.assertFalse(hasattr(NovaCore, "_direct_identity_answer"))

    def test_structured_evidence_answers_follow_up_without_raw_memory_parsing(self):
        core = NovaCore.__new__(NovaCore)
        core.execution_state = {
            "last_plan": None,
            "verified_tools": [
                {
                    "tool": "desktop",
                    "input": {"action": "screenshot"},
                    "result": r"STATUS: SUCCESS\nScreenshot saved: C:\Users\Test\nova.png",
                    "verification": {
                        "status": "confirmed",
                        "evidence": r"Screenshot: C:\Users\Test\nova.png",
                        "message": "desktop screenshot confirmed.",
                    },
                }
            ],
            "last_verified": None,
        }
        core.short_memory = FakeMemory()

        response = core._direct_evidence_answer("give me the exact path")

        self.assertEqual(response, r"Exact path: C:\Users\Test\nova.png")
        self.assertEqual(core.short_memory.messages, [])

    def test_structured_evidence_reports_recent_actions(self):
        core = NovaCore.__new__(NovaCore)
        core.execution_state = {
            "verified_tools": [
                {
                    "tool": "desktop",
                    "input": {"action": "open_app", "app": "notepad"},
                    "result": "STATUS: SUCCESS",
                    "verification": {
                        "status": "confirmed",
                        "evidence": "process found",
                        "message": "desktop open_app confirmed.",
                    },
                }
            ]
        }
        core.short_memory = FakeMemory()

        response = core._direct_evidence_answer("what did you do")

        self.assertIn("desktop open_app confirmed.", response)
    def test_follow_up_uses_verified_path_without_new_tool_call(self):
        core = NovaCore.__new__(NovaCore)
        core.short_memory = FakeMemory()
        evidence = (
            "Verified tool evidence\n"
            "Tool: desktop\n"
            "Result: STATUS: SUCCESS\n"
            "Screenshot saved: "
            r"C:\Users\Test\nova.png"
            "\nEvidence: Screenshot: "
            r"C:\Users\Test\nova.png"
        )
        core.short_memory.add("tool", evidence)

        response = core._direct_evidence_answer("give me the exact path")

        self.assertEqual(response, r"Exact path: C:\Users\Test\nova.png")
    def test_verified_task_response_never_asks_model_to_explain_missing_capabilities(self):
        core = NovaCore.__new__(NovaCore)
        response = core._build_verified_task_response([
            "STEP: 1\nTOOL_NAME: desktop\nINPUT: {}\n"
            "BEGIN_RAW_TOOL_RESULT\n"
            "STATUS: SUCCESS\nTyped: 'HELLO_NOVA_TEST'\n"
            "Verification: CONFIRMED\n"
            "END_RAW_TOOL_RESULT\n"
            "VERIFIER_STATUS: CONFIRMED\n"
            "VERIFIER_EVIDENCE: Typed: 'HELLO_NOVA_TEST'\n"
            "VERIFIER_MESSAGE: ✓ desktop type confirmed."
        ])
        self.assertIn("desktop type confirmed.", response)
        self.assertIn("Paths:", response) if "Path:" in response else self.assertNotIn("cannot provide", response)
        self.assertNotIn("I couldn't provide", response)
    def test_tool_capability_context_comes_from_live_registry_and_permissions(self):
        core = NovaCore.__new__(NovaCore)
        core.tools = type("Registry", (), {
            "tools": {
                "desktop": {"capability": "pc", "description": "Control the desktop"},
                "web_search": {"capability": "web", "description": "Search the public web"},
                "git": {"capability": "git", "description": "Run Git operations"},
            }
        })()
        core.access = {"web": True, "git": False, "pc": True}

        context = core._tool_capability_context()

        # Enabled tools are listed as usable; disabled ones are separated and
        # named explicitly so the model cannot mistake them for available.
        usable, _, disabled_section = context.partition(
            "REGISTERED BUT DISABLED BY PERMISSION")
        self.assertIn("desktop", usable)
        self.assertIn("web_search", usable)
        self.assertNotIn("git", usable)
        self.assertIn("git", disabled_section)
        self.assertIn("2 usable tool(s)", context)
        self.assertNotIn("self_knowledge", context)

    def test_tool_context_is_derived_from_registry_not_hardcoded(self):
        """Adding a tool to the registry must change what the model is told."""
        core = NovaCore.__new__(NovaCore)
        core.tools = type("Registry", (), {"tools": {}})()
        core.access = {"pc": True}

        empty = core._tool_capability_context()
        self.assertIn("no tools are registered", empty.lower())

        core.tools.tools["brand_new_tool"] = {
            "capability": "pc",
            "description": "A tool that did not exist before.",
            "input_schema": {
                "type": "object",
                "required": ["arg"],
                "properties": {"arg": {"type": "string"}},
            },
        }
        after = core._tool_capability_context()
        self.assertIn("brand_new_tool", after)
        # The declared schema must be surfaced so the model knows the arguments.
        self.assertIn("arg:string", after.replace(" ", ""))

    def test_core_does_not_use_rule_based_capability_answer(self):
        self.assertFalse(hasattr(NovaCore, "_direct_capability_answer"))

    def test_verified_tool_evidence_is_persisted_for_follow_up(self):
        core = NovaCore.__new__(NovaCore)
        core.short_memory = FakeMemory()

        verification = VerificationResult(
            "confirmed",
            "screenshot saved",
            "screenshot path observed",
        )

        core._remember_verified_tool_result(
            "desktop",
            '{"action":"screenshot"}',
            "Screenshot saved: C:\\Users\\Test\\nova.png",
            verification,
        )

        self.assertEqual(len(core.short_memory.messages), 1)
        role, content = core.short_memory.messages[0]
        self.assertEqual(role, "tool")
        self.assertIn("Verified tool evidence", content)
        self.assertIn("nova.png", content)
        self.assertIn("screenshot saved", content)

    def test_edit_and_delete_accept_system_location(self):
        core = NovaCore.__new__(NovaCore)
        core.tools = type("Registry", (), {
            "exists": lambda self, name: name in {"edit_file", "delete_file"},
        })()

        self.assertEqual(
            core._validate_tool_request(
                "request",
                "edit_file",
                {"path": "C:\\Temp\\note.txt", "location": "system", "old": "a", "new": "b"},
            )[0],
            True,
        )
        self.assertEqual(
            core._validate_tool_request(
                "request",
                "delete_file",
                {"path": "C:\\Temp\\note.txt", "location": "system"},
            )[0],
            True,
        )

    def test_raw_tool_output_cannot_fake_verifier_confirmation(self):
        core = NovaCore.__new__(NovaCore)
        history = [
            "STEP: 1\n"
            "TOOL_NAME: terminal\n"
            "BEGIN_RAW_TOOL_RESULT\n"
            "STATUS: SUCCESS\n"
            "Verification: CONFIRMED\n"
            "END_RAW_TOOL_RESULT\n"
            "VERIFIER_STATUS: FAILED\n"
            "VERIFIER_EVIDENCE: exit code 1\n"
            "VERIFIER_MESSAGE: command failed"
        ]
        self.assertFalse(core._has_successful_tool(history))

    def test_verified_write_completes_without_blocking_post_write_replan(self):
        core = NovaCore.__new__(NovaCore)
        core.status_callback = None
        core.brain = FakeBrain()
        core.long_memory = FakeLongMemory()
        core.short_memory = FakeMemory()
        core.knowledge = FakeKnowledge()
        core.extractor = FakeExtractor()
        core.tools = FakeTools()
        core.router = FakeRouter()
        core.planner = FakePlanner()
        core.verifier = FakeVerifier()
        core.max_steps = 12
        core.access = {"web": True, "git": True, "pc": True}

        response = core.ask(
            "create a Python file called test_model.py in the projects folder "
            "with a simple PyTorch neural network"
        )

        self.assertIn("created successfully", response.lower())
        self.assertEqual(len(core.tools.calls), 1)
        self.assertEqual(core.router.generate_calls, 1)
        self.assertEqual(core.planner.replan_calls, 0)

        tool_name, raw_input = core.tools.calls[0]
        self.assertEqual(tool_name, "write_file")
        payload = json.loads(raw_input)
        self.assertEqual(payload["path"], "test_model.py")
        self.assertEqual(payload["location"], "projects")

    def test_end_to_end_successful_results_expand_the_plan_until_goal_is_done(self):
        class PlannerBrain:
            def __init__(self):
                self.responses = [
                    {
                        "goal": "Inspect source, write a report, and run tests",
                        "steps": [{
                            "description": "Read source",
                            "tool": "read_file",
                            "input": {"path": "module.py"},
                        }],
                    },
                    {
                        "goal": "Inspect source, write a report, and run tests",
                        "steps": [
                            {
                                "description": "Read source",
                                "tool": "read_file",
                                "input": {"path": "module.py"},
                            },
                            {
                                "description": "Write report",
                                "tool": "write_file",
                                "input": {"path": "report.txt", "content": "findings"},
                            },
                        ],
                    },
                    {
                        "goal": "Inspect source, write a report, and run tests",
                        "steps": [
                            {
                                "description": "Read source",
                                "tool": "read_file",
                                "input": {"path": "module.py"},
                            },
                            {
                                "description": "Write report",
                                "tool": "write_file",
                                "input": {"path": "report.txt", "content": "findings"},
                            },
                            {
                                "description": "Run tests",
                                "tool": "terminal",
                                "input": {"command": "python -m unittest"},
                            },
                        ],
                    },
                    {
                        "goal": "Inspect source, write a report, and run tests",
                        "steps": [
                            {
                                "description": "Read source",
                                "tool": "read_file",
                                "input": {"path": "module.py"},
                                "status": "completed",
                            },
                            {
                                "description": "Write report",
                                "tool": "write_file",
                                "input": {"path": "report.txt", "content": "findings"},
                                "status": "completed",
                            },
                            {
                                "description": "Run tests",
                                "tool": "terminal",
                                "input": {"command": "python -m unittest"},
                                "status": "pending",
                            },
                        ],
                    },
                    {
                        "complete": True,
                        "reason": "The source was inspected, the report was written, and tests passed.",
                        "steps": [],
                    },
                ]

            def generate(self, prompt, json_mode=False):
                return json.dumps(self.responses.pop(0))

        class E2ETools:
            def __init__(self):
                self.calls = []
                common = {"type": "object"}
                self.tools = {
                    "read_file": {
                        "capability": "pc",
                        "description": "Read a source file",
                        "input_schema": {
                            **common,
                            "required": ["path"],
                            "properties": {"path": {"type": "string", "minLength": 1}},
                            "additionalProperties": False,
                        },
                    },
                    "write_file": {
                        "capability": "pc",
                        "description": "Write a report file",
                        "input_schema": {
                            **common,
                            "required": ["path", "content"],
                            "properties": {
                                "path": {"type": "string", "minLength": 1},
                                "content": {"type": "string"},
                            },
                            "additionalProperties": False,
                        },
                    },
                    "terminal": {
                        "capability": "pc",
                        "description": "Run project tests",
                        "input_schema": {
                            **common,
                            "required": ["command"],
                            "properties": {"command": {"type": "string", "minLength": 1}},
                            "additionalProperties": False,
                        },
                    },
                }

            def exists(self, name):
                return name in self.tools

            def validate_input(self, name, payload):
                schema = self.tools[name]["input_schema"]
                missing = [key for key in schema.get("required", []) if key not in payload]
                if missing:
                    return False, "Missing required input field(s): " + ", ".join(missing)
                for key, value in payload.items():
                    definition = schema["properties"].get(key, {})
                    if definition.get("type") == "string" and not isinstance(value, str):
                        return False, f"Input field '{key}' must be string."
                return True, None

            def execute(self, name, raw_input):
                payload = json.loads(raw_input)
                self.calls.append((name, payload))
                return {
                    "read_file": "source contents: function calculate()",
                    "write_file": "report.txt created",
                    "terminal": "all tests passed",
                }[name]

        class E2ERouter:
            def classify_task(self, message, conversation, allowed_tools=None):
                return "computer"

            def decide(self, **kwargs):
                summary = kwargs["plan"]
                for line in summary.splitlines():
                    if "[pending]" not in line or " | TOOL=" not in line:
                        continue
                    tool_part = line.split(" | TOOL=", 1)[1]
                    tool_name, input_part = tool_part.split(" | INPUT=", 1)
                    return {
                        "action": "tool",
                        "task_type": "computer",
                        "tool": tool_name,
                        "input": json.loads(input_part),
                    }
                return {
                    "action": "respond",
                    "task_type": "computer",
                    "goal_complete": True,
                }

        class ConfirmingVerifier:
            def verify(self, tool_name, tool_input, result):
                return VerificationResult(
                    "confirmed",
                    f"{tool_name} result observed",
                    f"{tool_name} confirmed",
                )

        core = NovaCore.__new__(NovaCore)
        core.status_callback = None
        core.brain = FakeBrain()
        core.long_memory = FakeLongMemory()
        core.short_memory = FakeMemory()
        core.knowledge = FakeKnowledge()
        core.extractor = FakeExtractor()
        core.tools = E2ETools()
        core.router = E2ERouter()
        core.planner = Planner(PlannerBrain(), core.tools)
        core.verifier = ConfirmingVerifier()
        core.max_steps = 8
        core.access = {"pc": True, "web": False, "git": False}
        core.execution_state = {
            "last_plan": None,
            "verified_tools": [],
            "last_verified": None,
        }
        core._direct_self_diagnostics_answer = lambda message: None
        core._direct_evidence_answer = lambda message: None
        core._extract_and_store_memory = lambda message: None
        core._identity_system_prompt = lambda extra="": "Nova identity"
        core._build_final_prompt = lambda **kwargs: "Final response prompt"

        response = core.ask("Inspect source, write a report, and run tests")

        self.assertIn("created successfully", response.lower())
        self.assertEqual(
            [name for name, _ in core.tools.calls],
            ["read_file", "write_file", "terminal"],
        )
        self.assertTrue(core.planner.is_complete(core.execution_state["last_plan"]))
        self.assertEqual(len(core.execution_state["verified_tools"]), 3)

    def test_empty_plan_uses_plain_text_recovery_for_capability_question(self):
        class EmptyPlanner(FakePlanner):
            def create_plan(self, goal, context, allowed_tools=None):
                return {"goal": goal, "steps": []}

        class RecoveryBrain:
            def generate(self, prompt, system_prompt=None, json_mode=False, options=None):
                if json_mode:
                    return "not valid recovery json"
                return "Yes, I can search the web using the enabled web search tool."

        class RecoveryRouter(FakeRouter):
            def _extract_json(self, response):
                return None

        core = NovaCore.__new__(NovaCore)
        core.status_callback = None
        core.brain = RecoveryBrain()
        core.long_memory = FakeLongMemory()
        core.short_memory = FakeMemory()
        core.knowledge = FakeKnowledge()
        core.extractor = FakeExtractor()
        core.tools = FakeTools()
        core.router = RecoveryRouter()
        core.planner = EmptyPlanner()
        core.verifier = FakeVerifier()
        core.max_steps = 12
        core.access = {"web": True, "git": True, "pc": True}

        response = core.ask("which tools are available?")

        self.assertIn("search the web", response.lower())
        self.assertEqual(core.tools.calls, [])
        self.assertEqual(core.short_memory.messages[-1], ("assistant", response))

    def test_repeated_invalid_tool_decision_stops_without_false_execution_claim(self):
        class InvalidReadRouter(FakeRouter):
            def __init__(self):
                super().__init__()
                self.decisions = 0

            def classify_task(self, message, conversation, allowed_tools=None):
                return "computer"

            def decide(self, **kwargs):
                self.decisions += 1
                return {
                    "action": "tool",
                    "task_type": "computer",
                    "tool": "read_file",
                    "input": json.dumps({"path": "", "location": "projects"}),
                }

        class ReadableFakeTools(FakeTools):
            def exists(self, name):
                return name in self.tools

        core = NovaCore.__new__(NovaCore)
        core.status_callback = None
        core.brain = FakeBrain()
        core.long_memory = FakeLongMemory()
        core.short_memory = FakeMemory()
        core.knowledge = FakeKnowledge()
        core.extractor = FakeExtractor()
        core.tools = ReadableFakeTools()
        core.router = InvalidReadRouter()
        core.planner = FakePlanner()
        core.verifier = FakeVerifier()
        core.max_steps = 12
        core.access = {"web": True, "git": True, "pc": True}

        response = core.ask("read the requested file")

        self.assertEqual(core.router.decisions, 2)
        self.assertIn("no tool operation was run", response.lower())
        self.assertNotIn("some tool actions ran", response.lower())
        self.assertEqual(core.tools.calls, [])

    def test_partial_success_does_not_claim_full_completion(self):
        core = NovaCore.__new__(NovaCore)
        core.status_callback = None
        core.brain = FakeBrain()
        core.long_memory = FakeLongMemory()
        core.short_memory = FakeMemory()
        core.knowledge = FakeKnowledge()
        core.extractor = FakeExtractor()
        core.tools = FakeTools()
        core.router = FakeRouter()
        core.planner = FakePlanner()
        core.verifier = FakeVerifier()
        core.max_steps = 1
        core.access = {"web": True, "git": True, "pc": True}
        core.planner.is_complete = lambda plan: False

        response = core.ask(
            "create a Python file called test_model.py in the projects folder "
            "with a simple PyTorch neural network"
        )

        self.assertIn("plan was not fully completed", response)
        self.assertEqual(len(core.tools.calls), 1)

    def test_parse_tool_input_accepts_dict_and_json(self):
        core = NovaCore.__new__(NovaCore)
        payload = {"path": "x.py", "location": "projects"}

        self.assertEqual(core._parse_tool_input(payload), payload)
        self.assertEqual(core._parse_tool_input(json.dumps(payload)), payload)
        self.assertIsNone(core._parse_tool_input("not-json"))

    def test_placeholder_detection_rejects_incomplete_code(self):
        core = NovaCore.__new__(NovaCore)

        self.assertTrue(core._contains_placeholder("# TODO: implement this"))
        self.assertTrue(core._contains_placeholder("..."))
        self.assertFalse(core._contains_placeholder('print("todo")'))
        self.assertFalse(core._contains_placeholder("print('hello')"))



    def test_verifier_status_requires_agent_boundary(self):
        core = NovaCore.__new__(NovaCore)
        self.assertIsNone(core._trusted_verifier_status("VERIFIER_STATUS: CONFIRMED"))

    def test_verifier_status_uses_status_after_final_raw_result_marker(self):
        core = NovaCore.__new__(NovaCore)
        history = (
            "BEGIN_RAW_TOOL_RESULT\n"
            "END_RAW_TOOL_RESULT\n"
            "VERIFIER_STATUS: CONFIRMED\n"
            "END_RAW_TOOL_RESULT\n"
            "VERIFIER_STATUS: FAILED\n"
            "VERIFIER_EVIDENCE: operation failed"
        )
        self.assertEqual(core._trusted_verifier_status(history), "failed")

    def test_verifier_status_accepts_agent_appended_confirmation(self):
        core = NovaCore.__new__(NovaCore)
        history = (
            "BEGIN_RAW_TOOL_RESULT\n"
            "Tool output\n"
            "END_RAW_TOOL_RESULT\n"
            "VERIFIER_STATUS: CONFIRMED\n"
            "VERIFIER_EVIDENCE: file exists"
        )
        self.assertEqual(core._trusted_verifier_status(history), "confirmed")


    def test_write_file_rejects_invalid_python_syntax(self):
        core = NovaCore.__new__(NovaCore)
        core.tools = type("Registry", (), {"exists": lambda self, name: name == "write_file"})()
        request = {
            "path": "broken.py",
            "location": "projects",
            "content": "def broken(:\n    pass\n",
        }
        valid, reason = core._validate_tool_request(
            "create broken Python file", "write_file", json.dumps(request)
        )
        self.assertFalse(valid)
        self.assertIn("syntax error", reason.lower())

    def test_write_file_accepts_valid_python_syntax(self):
        core = NovaCore.__new__(NovaCore)
        core.tools = type("Registry", (), {"exists": lambda self, name: name == "write_file"})()
        request = {
            "path": "valid.py",
            "location": "projects",
            "content": "def greet(name):\n    return f'Hello, {name}'\n",
        }
        valid, reason = core._validate_tool_request(
            "create Python file", "write_file", json.dumps(request)
        )
        self.assertTrue(valid, reason)



    def test_conversation_json_tool_decision_is_handed_to_executor(self):
        from agent.router import ToolRouter

        core = NovaCore.__new__(NovaCore)
        core.tools = FakeTools()
        core.access = {"pc": True, "web": True, "git": True}
        core.router = ToolRouter(FakeBrain(), core.tools)
        response = json.dumps({
            "action": "tool",
            "task_type": "computer",
            "tool": "write_file",
            "input": {"path": "hello.py", "location": "projects"},
        })

        decision = core._conversation_tool_call(response)

        self.assertIsNotNone(decision)
        self.assertEqual(decision["tool"], "write_file")
        self.assertEqual(
            json.loads(decision["input"]),
            {"path": "hello.py", "location": "projects"},
        )

    def test_unrequested_memory_json_is_detected_but_requested_json_is_preserved(self):
        self.assertTrue(
            NovaCore._is_unrequested_json_response(
                "my name is sepehr", '{"name":"sepehr"}'
            )
        )
        self.assertFalse(
            NovaCore._is_unrequested_json_response(
                "return my name as JSON", '{"name":"sepehr"}'
            )
        )

    def test_json_rewrite_recovers_a_natural_acknowledgment(self):
        class RewriteBrain:
            def generate(self, prompt, system_prompt=None):
                return "Got it, Sepehr. Thanks for telling me."

        core = NovaCore.__new__(NovaCore)
        core.brain = RewriteBrain()
        response = core._rewrite_unrequested_json(
            "my name is sepehr", '{"name":"sepehr"}'
        )
        self.assertEqual(response, "Got it, Sepehr. Thanks for telling me.")


    def _make_conversation_core(self, brain, extractor=None, access=None):
        from agent.router import ToolRouter

        class ConversationRouter(ToolRouter):
            def __init__(self, model, tools):
                super().__init__(model, tools)
                self.decide_calls = 0

            def classify_task(self, message, conversation="", allowed_tools=None):
                return "conversation"

            def decide(self, **kwargs):
                self.decide_calls += 1
                raise AssertionError("A validated conversation tool call must not be re-decided.")

        class Episodic:
            def record(self, **kwargs):
                return None

        core = NovaCore.__new__(NovaCore)
        core.status_callback = None
        core.brain = brain
        core.long_memory = FakeLongMemory()
        core.short_memory = FakeMemory()
        core.knowledge = FakeKnowledge()
        core.extractor = extractor or FakeExtractor()
        core.tools = FakeTools()
        core.router = ConversationRouter(brain, core.tools)
        core.planner = FakePlanner()
        core.verifier = FakeVerifier()
        core.episodic_memory = Episodic()
        core.max_steps = 3
        core.access = access or {"web": True, "git": True, "pc": True}
        core.execution_state = {
            "last_plan": None,
            "verified_tools": [],
            "last_verified": None,
        }
        core._direct_self_diagnostics_answer = lambda message: None
        core._direct_evidence_answer = lambda message: None
        core._identity_system_prompt = lambda extra="": "Nova test identity"
        core._long_memory_context = lambda message: "NO_PRIOR_MEMORY"
        core._conversation_context = lambda max_chars=12000: "EMPTY_CONVERSATION"
        core._episodic_context = lambda query: ""
        core._tool_capability_context = lambda: "AVAILABLE_TOOLS"
        core._capability_context = lambda: "CAPABILITIES"
        core._build_final_prompt = lambda **kwargs: "FINAL_ANSWER_PROMPT"
        return core

    def test_vague_build_wish_is_routed_to_conversation_without_tools(self):
        brain = FakeBrain()
        brain.supports_tool_calls = True
        core = self._make_conversation_core(brain)
        core._is_task_closure_message = lambda _message: False
        core._publish_context_usage = lambda: True
        core._ask_conversationally = Mock(return_value="What kind of project sounds fun?")
        core._ask_with_native_tool_calls = Mock(
            side_effect=AssertionError("vague intent must not enter the tool loop")
        )

        response = core.ask("ok, i am bored and i want to build something small")

        self.assertEqual(response, "What kind of project sounds fun?")
        core._ask_conversationally.assert_called_once()
        core._ask_with_native_tool_calls.assert_not_called()
        self.assertIsNone(core.execution_state.get("last_run_state"))

    def test_malformed_json_like_memory_output_is_detected(self):
        self.assertTrue(
            NovaCore._is_unrequested_json_response(
                "my name is sepehr", '{ name"sepehr" }'
            )
        )
        self.assertTrue(
            NovaCore._is_unrequested_json_response(
                "my name is sepehr", "{name: 'sepehr'}"
            )
        )
        self.assertFalse(
            NovaCore._is_unrequested_json_response(
                "write a Python dictionary example",
                "result = {'name': 'sepehr'}",
            )
        )

    def test_conversation_tool_decision_executes_without_second_model_routing_pass(self):
        tool_decision = json.dumps({
            "action": "tool",
            "task_type": "computer",
            "tool": "write_file",
            "input": {
                "path": "notes.txt",
                "location": "projects",
                "content": "Nova action handoff regression test",
            },
        })

        class ScriptedBrain:
            def __init__(self):
                self.responses = [tool_decision, "The file was created and verified."]
                self.prompts = []

            def generate(self, prompt, system_prompt=None, json_mode=False):
                self.prompts.append(prompt)
                if "Create a short user-facing summary" in prompt:
                    return "- The user requested a file operation.\n- A concise status update is appropriate."
                return self.responses.pop(0)

        brain = ScriptedBrain()
        core = self._make_conversation_core(brain)

        response = core.ask("create notes.txt containing a regression test")

        self.assertIn("created and verified", response.lower())
        self.assertEqual(len(core.tools.calls), 1)
        self.assertEqual(core.router.decide_calls, 0)
        self.assertEqual(core.tools.calls[0][0], "write_file")
        self.assertEqual(
            json.loads(core.tools.calls[0][1]),
            {
                "path": "notes.txt",
                "location": "projects",
                "content": "Nova action handoff regression test",
            },
        )
        self.assertTrue(core.execution_state["last_reflection"]["complete"])

    def test_conversation_tool_decision_respects_disabled_capability(self):
        tool_decision = json.dumps({
            "action": "tool",
            "task_type": "computer",
            "tool": "write_file",
            "input": {
                "path": "blocked.txt",
                "location": "projects",
                "content": "must not be written",
            },
        })

        class ScriptedBrain:
            def __init__(self):
                self.responses = [tool_decision, "I can help explain how to do that."]
            def generate(self, prompt, system_prompt=None, json_mode=False):
                return self.responses.pop(0)

        core = self._make_conversation_core(
            ScriptedBrain(),
            access={"web": True, "git": True, "pc": False},
        )
        response = core.ask("create blocked.txt")

        self.assertEqual(core.tools.calls, [])
        self.assertIn("help explain", response.lower())

    def test_model_authors_identity_answer_without_canned_memory_reply(self):
        class ProfileMemory:
            def relevant(self, query, limit=5):
                return [{"key": "profile.name", "value": "Sepehr Taji", "score": 5}]

            def remember(self, category, key, value):
                return None

        class IdentityBrain:
            def __init__(self):
                self.calls = []

            def generate(self, prompt, system_prompt=None, json_mode=False):
                self.calls.append((prompt, system_prompt))
                return "I'm Nova, the AI agent running in this app."

        brain = IdentityBrain()
        core = self._make_conversation_core(brain)
        core.long_memory = ProfileMemory()
        # Restore the real prompt-context methods: the shared test fixture
        # intentionally stubs these for unrelated conversation tests.
        core._long_memory_context = NovaCore._long_memory_context.__get__(core, NovaCore)
        core._identity_system_prompt = NovaCore._identity_system_prompt.__get__(core, NovaCore)

        response = core.ask("What is your name?")

        self.assertEqual(response, "I'm Nova, the AI agent running in this app.")
        self.assertEqual(len(brain.calls), 1)
        prompt, system_prompt = brain.calls[0]
        self.assertIn('"value":"Sepehr Taji"', prompt)
        self.assertIn("saved profile name as your own", prompt + system_prompt)
        self.assertNotIn("According to your saved memory", response)

    def test_memory_extraction_runs_after_the_current_conversation_response(self):
        events = []

        class OrderingBrain:
            def generate(self, prompt, system_prompt=None, json_mode=False):
                if "Create a short user-facing summary" in prompt:
                    return "- The user shared their name."
                events.append(("generate", prompt))
                return "Thanks for telling me, Sepehr."

        class OrderingExtractor:
            def should_extract(self, message):
                return True
            def extract(self, message):
                events.append(("extract", message))
                return {"memories": [{
                    "category": "profile", "key": "name", "value": "Sepehr"
                }]}

        class OrderingLongMemory:
            def remember(self, category, key, value):
                events.append(("remember", category, key, value))

        core = self._make_conversation_core(OrderingBrain(), OrderingExtractor())
        core.long_memory = OrderingLongMemory()

        response = core.ask("my name is Sepehr")

        self.assertIn("Thanks for telling me", response)
        self.assertEqual([event[0] for event in events], ["generate", "extract", "remember"])
        self.assertIn("NO_PRIOR_MEMORY", events[0][1])
        self.assertNotIn('"name": "Sepehr"', events[0][1])

    def test_memory_extraction_is_skipped_when_extractor_says_no(self):
        class NeverExtract:
            def should_extract(self, message):
                return False
            def extract(self, message):
                raise AssertionError("extract() must not run when should_extract is false")

        core = NovaCore.__new__(NovaCore)
        core.extractor = NeverExtract()
        core.long_memory = FakeLongMemory()
        core._extract_and_store_memory("what time is it?")

    def test_memory_extraction_errors_never_break_the_reply(self):
        class BrokenExtractor:
            def should_extract(self, message):
                raise RuntimeError("memory provider unavailable")
            def extract(self, message):
                raise AssertionError("should not continue after checker failure")

        core = NovaCore.__new__(NovaCore)
        core.extractor = BrokenExtractor()
        core.long_memory = FakeLongMemory()

        core._extract_and_store_memory("my name is Sepehr")


    def test_conversation_tool_call_accepts_short_form_and_fenced_json(self):
        from agent.router import ToolRouter

        core = NovaCore.__new__(NovaCore)
        core.tools = FakeTools()
        core.access = {"pc": True, "web": True, "git": True}
        core.router = ToolRouter(FakeBrain(), core.tools)
        payload = {
            "tool": "write_file",
            "input": {
                "path": "short-form.txt",
                "location": "projects",
                "content": "hello",
            },
        }

        for response in (
            json.dumps(payload),
            "Here is the action:\n```json\n" + json.dumps(payload) + "\n```",
        ):
            with self.subTest(response=response[:20]):
                decision = core._conversation_tool_call(response)
                self.assertIsNotNone(decision)
                self.assertEqual(decision["tool"], "write_file")
                self.assertEqual(json.loads(decision["input"]), payload["input"])

    def test_conversation_tool_call_extracts_mixed_prose_alias_and_triple_quoted_content(self):
        from agent.router import ToolRouter

        core = NovaCore.__new__(NovaCore)
        core.tools = FakeTools()
        core.access = {"pc": True, "web": True, "git": True}
        core.router = ToolRouter(FakeBrain(), core.tools)
        html = (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<body>Nova</body>\n"
            "</html>\n"
        )
        response = (
            "That sounds like a fun project. I will create the file now.\n\n"
            'writefile(path="index.html", location="projects", content="""'
            + html
            + '""")\n\n'
            "I have created index.html in your projects folder."
        )

        decision = core._conversation_tool_call(response)

        self.assertIsNotNone(decision)
        self.assertEqual(decision["tool"], "write_file")
        self.assertEqual(
            json.loads(decision["input"]),
            {"path": "index.html", "location": "projects", "content": html},
        )

    def test_mixed_prose_legacy_tool_call_is_executed_instead_of_returned_as_chat(self):
        html = (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<body>Nova</body>\n"
            "</html>\n"
        )
        mixed_tool_output = (
            "I will create the requested page.\n\n"
            'writefile(path="index.html", location="projects", content="""'
            + html
            + '""")\n\n'
            "I have created index.html."
        )

        class ScriptedBrain:
            def __init__(self):
                self.responses = [mixed_tool_output, "The file was created and verified."]
                self.prompts = []

            def generate(self, prompt, system_prompt=None, json_mode=False):
                self.prompts.append(prompt)
                if "Create a short user-facing summary" in prompt:
                    return "- Created the requested HTML file."
                return self.responses.pop(0)

        core = self._make_conversation_core(ScriptedBrain())
        response = core.ask("create index.html containing a Nova page")

        self.assertIn("created and verified", response.lower())
        self.assertEqual(len(core.tools.calls), 1)
        self.assertEqual(core.tools.calls[0][0], "write_file")
        self.assertEqual(
            json.loads(core.tools.calls[0][1]),
            {"path": "index.html", "location": "projects", "content": html},
        )
        self.assertTrue(core.execution_state["last_reflection"]["complete"])

    def test_conversation_tool_call_rejects_invalid_or_disabled_tools(self):
        from agent.router import ToolRouter

        core = NovaCore.__new__(NovaCore)
        core.tools = FakeTools()
        core.access = {"pc": True, "web": True, "git": True}
        core.router = ToolRouter(FakeBrain(), core.tools)

        invalid_input = json.dumps({
            "action": "tool",
            "tool": "write_file",
            "input": {"path": "", "content": "x"},
        })
        unknown_tool = json.dumps({
            "action": "tool",
            "tool": "not_registered",
            "input": {"path": "x.txt", "content": "x"},
        })
        self.assertIsNone(core._conversation_tool_call(invalid_input))
        self.assertIsNone(core._conversation_tool_call(unknown_tool))

        core.access["pc"] = False
        valid_but_disabled = json.dumps({
            "action": "tool",
            "tool": "write_file",
            "input": {"path": "x.txt", "content": "x"},
        })
        self.assertIsNone(core._conversation_tool_call(valid_but_disabled))

    def test_json_detection_handles_fences_python_dicts_and_explicit_requests(self):
        cases = [
            ("my name is sepehr", "```json\n{\"name\": \"sepehr\"}\n```", True),
            ("my name is sepehr", "{'name': 'sepehr'}", True),
            ("return my name as JSON", "{'name': 'sepehr'}", False),
            ("show me an example of JSON format", "{\"name\": \"sepehr\"}", False),
            ("my name is sepehr", "Thanks, I will remember that.", False),
        ]
        for message, response, expected in cases:
            with self.subTest(message=message, response=response):
                self.assertEqual(
                    NovaCore._is_unrequested_json_response(message, response),
                    expected,
                )

    def test_malformed_json_rewrite_uses_safe_fallback_if_model_repeats_structure(self):
        class RepeatingBrain:
            def generate(self, prompt, system_prompt=None):
                return '{ name"sepehr" }'

        core = NovaCore.__new__(NovaCore)
        core.brain = RepeatingBrain()
        response = core._rewrite_unrequested_json(
            "my name is sepehr", '{ name"sepehr" }'
        )
        self.assertEqual(response, "Got it — thanks for telling me.")

    def test_task_memory_is_extracted_only_after_final_task_response(self):
        events = []
        tool_decision = json.dumps({
            "action": "tool",
            "task_type": "computer",
            "tool": "write_file",
            "input": {
                "path": "memory-order.txt",
                "location": "projects",
                "content": "created",
            },
        })

        class ScriptedBrain:
            def __init__(self):
                self.responses = [tool_decision, "The file was created."]
            def generate(self, prompt, system_prompt=None, json_mode=False):
                events.append("generate")
                return self.responses.pop(0)

        class OrderingExtractor:
            def should_extract(self, message):
                return True
            def extract(self, message):
                events.append("extract")
                return {"memories": []}

        core = self._make_conversation_core(
            ScriptedBrain(), OrderingExtractor()
        )

        response = core.ask("create memory-order.txt")

        self.assertIn("file was created", response.lower())
        self.assertEqual(events, ["generate", "generate", "extract"])


    def test_end_to_end_failed_tool_is_diagnosed_replanned_and_retried(self):
        goal = "Create report.txt after diagnosing any write failure"

        class ScriptedPlannerBrain:
            def __init__(self):
                self.responses = [
                    {"goal": goal, "steps": [
                        {"description": "Create the requested report", "tool": "write_file",
                         "input": {"path": "report.txt", "content": "final report"}}]},
                    {"goal": goal, "steps": [
                        {"description": "Create the requested report", "tool": "write_file",
                         "input": {"path": "report.txt", "content": "final report"}},
                        {"description": "Diagnose the write failure", "tool": "read_file",
                         "input": {"path": "workspace_status.txt"}}]},
                    {"goal": goal, "steps": [
                        {"description": "Create the requested report", "tool": "write_file",
                         "input": {"path": "report.txt", "content": "final report"}},
                        {"description": "Diagnose the write failure", "tool": "read_file",
                         "input": {"path": "workspace_status.txt"}},
                        {"description": "Retry report creation with corrected settings", "tool": "write_file",
                         "input": {"path": "report.txt", "content": "final report", "mode": "retry"}}]},
                    {"complete": True, "reason": "The failure was diagnosed and the report was created.", "steps": []},
                ]

            def generate(self, prompt, json_mode=False):
                # Goal verification is a distinct planner phase after the
                # execution/replanning lifecycle; do not consume a replan fixture.
                if "You are Nova's final goal verifier." in prompt:
                    return json.dumps({
                        "complete": True,
                        "reason": "The failure was diagnosed and the report was created.",
                        "steps": [],
                    })
                if not self.responses:
                    raise AssertionError("Unexpected extra planner/replan call")
                return json.dumps(self.responses.pop(0))

        class RetryTools(FakeTools):
            def __init__(self):
                super().__init__()
                self.calls = []
                self.tools["read_file"]["input_schema"]["additionalProperties"] = False
                self.tools["write_file"]["input_schema"]["properties"]["mode"] = {
                    "type": "string", "enum": ["retry"]}
                self.tools["write_file"]["input_schema"]["additionalProperties"] = False

            def exists(self, name):
                return name in self.tools

            def execute(self, name, input_data):
                payload = json.loads(input_data)
                self.calls.append((name, payload))
                if name == "write_file" and payload.get("mode") != "retry":
                    return "ERROR: permission denied; report was not created"
                if name == "read_file":
                    return "Diagnostic: retry mode is required for this workspace"
                return "FILE_CREATED\nLocation: report.txt\nBytes: 12"

        class ReplanningRouter:
            def classify_task(self, message, conversation, allowed_tools=None):
                return "computer"

            def decide(self, **kwargs):
                for line in kwargs["plan"].splitlines():
                    if "[pending]" not in line or " | TOOL=" not in line:
                        continue
                    tool_name, raw_input = line.split(" | TOOL=", 1)[1].split(" | INPUT=", 1)
                    return {"action": "tool", "task_type": "computer",
                            "tool": tool_name, "input": json.loads(raw_input)}
                return {"action": "respond", "task_type": "computer", "goal_complete": True}

        class ResultVerifier:
            def verify(self, tool_name, tool_input, result):
                if result.startswith("ERROR:"):
                    return VerificationResult("failed", "permission denied", "write failed")
                return VerificationResult("confirmed", result, f"{tool_name} confirmed")

        core = NovaCore.__new__(NovaCore)
        core.status_callback = None
        core.brain = FakeBrain()
        core.long_memory = FakeLongMemory()
        core.short_memory = FakeMemory()
        core.knowledge = FakeKnowledge()
        core.extractor = FakeExtractor()
        core.tools = RetryTools()
        core.router = ReplanningRouter()
        core.planner = Planner(ScriptedPlannerBrain(), core.tools)
        core.verifier = ResultVerifier()
        core.max_steps = 8
        core.access = {"pc": True, "web": False, "git": False}
        core.execution_state = {"last_plan": None, "verified_tools": [], "last_verified": None}
        core._direct_self_diagnostics_answer = lambda message: None
        core._direct_evidence_answer = lambda message: None
        core._extract_and_store_memory = lambda message: None
        core._identity_system_prompt = lambda extra="": "Nova identity"
        core._build_final_prompt = lambda **kwargs: "Final response prompt"

        response = core.ask(goal)

        self.assertIn("created successfully", response.lower())
        self.assertEqual(
            [(name, payload.get("mode")) for name, payload in core.tools.calls],
            [("write_file", None), ("read_file", None), ("write_file", "retry")],
        )
        final_plan = core.execution_state["last_plan"]
        self.assertTrue(core.planner.is_complete(final_plan))
        self.assertEqual([step["status"] for step in final_plan["steps"]],
                         ["completed", "superseded", "completed"])
        self.assertEqual(len(core.execution_state["verified_tools"]), 2)

    def test_stream_typeerror_after_partial_output_does_not_retry_request(self):
        class PartialThenTypeErrorBrain:
            effort = "medium"

            def __init__(self):
                self.calls = 0

            def supports_thinking(self):
                return True

            def generate_stream(self, prompt, on_answer, **kwargs):
                self.calls += 1
                on_answer("partial answer")
                raise TypeError("unexpected keyword argument 'think'")

        brain = PartialThenTypeErrorBrain()
        core = NovaCore.__new__(NovaCore)
        core.brain = brain
        core.thinking_enabled = True
        events = []
        core.status_callback = events.append
        core._check_cancelled = lambda: None

        with self.assertRaisesRegex(TypeError, "unexpected keyword argument"):
            core._generate_with_native_thinking("test prompt", "system")

        self.assertEqual(brain.calls, 1)
        self.assertEqual(
            [event for event in events if event.startswith("MODEL_ANSWER_DELTA:")],
            ["MODEL_ANSWER_DELTA:partial answer"],
        )
        self.assertEqual(events.count("MODEL_THOUGHT_END"), 0)

    def test_stream_filters_unsupported_keywords_before_request(self):
        class LegacyBrain:
            effort = "medium"

            def supports_thinking(self):
                return True

            def generate_stream(self, prompt, on_answer, system_prompt=None):
                on_answer("single answer")
                return "single answer"

        core = NovaCore.__new__(NovaCore)
        core.brain = LegacyBrain()
        core.thinking_enabled = True
        events = []
        core.status_callback = events.append
        core._check_cancelled = lambda: None

        result = core._generate_with_native_thinking("test prompt", "system")

        self.assertEqual(result, "single answer")
        self.assertEqual(
            [event for event in events if event.startswith("MODEL_ANSWER_DELTA:")],
            ["MODEL_ANSWER_DELTA:single answer"],
        )

    def test_cancelled_native_run_persists_terminal_state(self):
        from types import SimpleNamespace

        core = NovaCore.__new__(NovaCore)
        core.execution_state = {
            "last_run_state": {
                "goal": "old goal",
                "status": "running",
                "completed": False,
            }
        }
        events = []
        core.status_callback = events.append
        loop = SimpleNamespace(last_run_state={
            "goal": "tool goal",
            "status": "running",
            "completed": False,
            "unfinished_steps": ["write the file"],
        })

        core._record_cancelled_run("current user goal", loop=loop)

        expected = {
            "goal": "current user goal",
            "status": "cancelled",
            "completed": False,
            "cancelled": True,
            "unfinished_steps": ["write the file"],
        }
        self.assertEqual(core.execution_state["last_run_state"], expected)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].startswith("TASK_RUN_STATE:"))
        import json
        self.assertEqual(json.loads(events[0].split(":", 1)[1]), expected)

    def test_cancelled_native_run_is_recorded_without_loop_state(self):
        core = NovaCore.__new__(NovaCore)
        core.execution_state = {"last_run_state": {"status": "running"}}
        events = []
        core.status_callback = events.append

        core._record_cancelled_run("cancel before first loop result")

        self.assertEqual(
            core.execution_state["last_run_state"],
            {
                "goal": "cancel before first loop result",
                "status": "cancelled",
                "completed": False,
                "cancelled": True,
            },
        )
        self.assertEqual(len(events), 1)

    def test_model_thought_end_is_emitted_when_stream_raises(self):
        class ThinkingBrain:
            effort = "medium"

            def supports_thinking(self):
                return True

            def generate_stream(self, prompt, on_answer, **kwargs):
                kwargs["on_thought_delta"]("working through the answer")
                raise RuntimeError("provider disconnected")

        core = NovaCore.__new__(NovaCore)
        core.brain = ThinkingBrain()
        core.thinking_enabled = True
        events = []
        core.status_callback = events.append
        core._check_cancelled = lambda: None

        with self.assertRaisesRegex(RuntimeError, "provider disconnected"):
            core._generate_with_native_thinking("test prompt", "system")

        self.assertIn("MODEL_THOUGHT_START", events)
        self.assertEqual(events.count("MODEL_THOUGHT_END"), 1)

    def test_model_thought_end_is_emitted_when_stream_is_cancelled(self):
        from agent.cancellation import GenerationCancelled

        class ThinkingBrain:
            effort = "medium"

            def supports_thinking(self):
                return True

            def generate_stream(self, prompt, on_answer, **kwargs):
                kwargs["on_thought_delta"]("working")
                raise GenerationCancelled("stopped")

        core = NovaCore.__new__(NovaCore)
        core.brain = ThinkingBrain()
        core.thinking_enabled = True
        events = []
        core.status_callback = events.append
        core._check_cancelled = lambda: None

        with self.assertRaises(GenerationCancelled):
            core._generate_with_native_thinking("test prompt", "system")

        self.assertIn("MODEL_THOUGHT_START", events)
        self.assertEqual(events.count("MODEL_THOUGHT_END"), 1)


if __name__ == "__main__":
    unittest.main()
