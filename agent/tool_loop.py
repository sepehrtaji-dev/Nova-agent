"""Model-driven tool execution loop.

The model chooses tools from the live registry, Nova executes validated calls,
and results are returned as tool messages. The model chooses the next step.
"""
from __future__ import annotations

import copy
import json
import re
import inspect

from agent.activity import (
    THINKING_ACTIVITY, format_activity, format_activity_event, format_phase_event,
)
from agent.cancellation import raise_if_cancelled
from tools.task_plan import normalize_plan
from agent.context_budget import (
    OUTPUT_RESERVE_TOKENS, compact_definitions, estimate_tokens, fit_messages, fit_prompt_components, message_tokens,
)
from agent.goals import (
    describe_unmet, goal_tools, infer_goals, record_goal_result, unmet_goals, waive_unavailable,
)


# Failures that retrying cannot fix (the session simply does not allow the tool).
_PERMANENT_FAILURES = (
    "is disabled by session permissions",
    "is not enabled in this session",
    "is not registered",
)


def _model_facing_schema(schema):
    """Return a provider schema containing only arguments the model must supply.

    Runtime-injected fields marked ``x-generated`` remain in the registry's
    validation schema, but must not be advertised as model arguments. In
    particular, advertising a generated field as required contradicts the
    tool preparer and can make smaller models emit placeholders or skip a
    perfectly valid tool call.
    """
    result = copy.deepcopy(schema) if isinstance(schema, dict) else {"type": "object", "properties": {}}

    def strip_generated(node):
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                generated = {
                    name for name, definition in properties.items()
                    if isinstance(definition, dict) and definition.get("x-generated") is True
                }
                for name in generated:
                    properties.pop(name, None)
                required = node.get("required")
                if isinstance(required, list):
                    remaining = [name for name in required if name not in generated]
                    if remaining:
                        node["required"] = remaining
                    else:
                        node.pop("required", None)
            for value in node.values():
                strip_generated(value)
        elif isinstance(node, list):
            for value in node:
                strip_generated(value)

    strip_generated(result)
    return result


def _is_permanent_failure(result):
    error = str(result.get("error") or "") if isinstance(result, dict) else ""
    return any(marker in error for marker in _PERMANENT_FAILURES)


_FILE_EXTENSION = r"(?:md|txt|json|csv|html?|py|js|ts|ya?ml|toml|ini|cfg|log|c|cpp|h|java|rs|go|sh|docx?|pdf)"
_FILE_VERB = r"(?:write|create|make|save|generate|produce|draft|export|put|store|output)"
_FILE_NAME = re.compile(
    rf"\b{_FILE_VERB}\b\s+(?:(?:the|a|an|my|me|new|updated|final|output|results)\s+){{0,2}}"
    rf"([\w-]+\.{_FILE_EXTENSION})\b"
    rf"|\b{_FILE_VERB}\b[^.!?\n]{{0,60}}?\b(?:to|as|into|named|called)\s+"
    rf"([\w-]+\.{_FILE_EXTENSION})\b",
    re.IGNORECASE,
)


def _infer_output_path(request):
    """Return only an explicitly requested output path; never guess a filename."""
    text = str(request or "")
    named = _FILE_NAME.search(text)
    if named:
        return named.group(1) or named.group(2)
    if re.search(r"\b(?:write|create|make|save|generate|produce|draft|export)\b"
                 r"[^.!?\n]{0,24}\bread\s?me(?:\.md)?\b", text, re.IGNORECASE):
        return "README.md"
    return None


class ToolLoopError(RuntimeError):
    """Raised when a model tool-call turn cannot be processed safely."""


def _value(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_tool_call(raw, round_index, call_index):
    function = _value(raw, "function", {})
    name = _value(function, "name")
    arguments = _value(function, "arguments", {})
    call_id = _value(raw, "id") or f"nova_call_{round_index}_{call_index}"
    parse_error = None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            parse_error = f"Arguments for tool '{name}' are not valid JSON: {exc.msg}."
            arguments = {}
    if not isinstance(name, str) or not name.strip():
        raise ToolLoopError("Model returned a tool call without a valid name.")
    if not isinstance(arguments, dict):
        parse_error = f"Arguments for tool '{name}' must be a JSON object."
        arguments = {}
    return {
        "id": str(call_id),
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }, name, arguments, parse_error


class ToolCallingLoop:
    """Provider-neutral agentic loop over an OpenAI/Ollama-style tool interface."""

    MAX_RESULT_CHARS = 40000
    MAX_CALLS_PER_TURN = 6
    # How many times a premature final answer may be sent back for more work
    # (a failed tool call, or checklist items still open) before it is accepted.
    MAX_CONTINUATIONS = 4
    # A model that keeps repeating the same call is stuck, not working. The same
    # call is run at most this many times per turn, and a call that already
    # failed this many times is not retried unchanged.
    MAX_IDENTICAL_CALLS = 3
    MAX_IDENTICAL_FAILURES = 2
    # Rounds in a row where every call was a blocked repeat before the loop
    # stops asking for tools and makes the model summarize.
    MAX_BLOCKED_ROUNDS = 2
    # Prompt budget used when the backend does not report its context window
    # (hosted models have very large windows).
    DEFAULT_CONTEXT_TOKENS = 60000
    # Above this share of the window, tool descriptions are shortened.
    COMPACT_DEFINITIONS_SHARE = 0.35
    LEDGER_CHARS = 12000
    # Per-turn budgets by tool. A model can keep a search going forever by
    # rewording the query each time, which no exact-repeat check catches.
    TOOL_CALL_LIMITS = {"web_search": 5}
    # Successful searches after which research counts as done and the loop
    # offers only the tools that finish the rest of the request.
    ENOUGH_SEARCHES = 2
    # A tool that failed this many times in one turn is treated as unavailable.
    MAX_TOOL_FAILURES = 3
    # Empty assistant turns are a recoverable provider/model protocol outcome,
    # not a fatal agent-loop error. Bound recovery to avoid infinite retries.
    MAX_EMPTY_TURN_RECOVERIES = 2

    def __init__(
        self,
        brain,
        tools,
        verifier,
        allowed_tools,
        *,
        status=None,
        validate_input=None,
        prepare_context=None,
        on_result=None,
        on_answer_delta=None,
        on_thought_delta=None,
        max_rounds=12,
        cancel_event=None,
        max_continuations=None,
        context_window_tokens=None,
    ):
        self.brain = brain
        self.tools = tools
        self.verifier = verifier
        self.allowed_tools = set(allowed_tools or [])
        self.status = status
        self.validate_input = validate_input
        self.prepare_context = prepare_context
        self.on_result = on_result
        self.on_answer_delta = on_answer_delta
        self.on_thought_delta = on_thought_delta
        self.max_rounds = max(1, int(max_rounds or 12))
        self.cancel_event = cancel_event
        self.max_continuations = (
            self.MAX_CONTINUATIONS if max_continuations is None else max(0, int(max_continuations))
        )
        self._plan_steps = []
        self._thought_seen = False
        self._goals = []
        self._unavailable = set()
        self._unverified_calls = []
        self.last_run_state = {"status": "idle", "completed": False}
        self.context_window_tokens = context_window_tokens

    def _check_cancelled(self):
        raise_if_cancelled(self.cancel_event)

    def _status(self, message):
        if callable(self.status):
            try:
                self.status(str(message))
            except Exception:
                pass

    def _round_thought_callback(self):
        """Wrap on_thought_delta so each round's thinking starts on a new paragraph.

        Without a separator, the thinking from consecutive rounds runs together
        in the panel ("...search the web.I'll search the web...").
        """
        callback = self.on_thought_delta
        if not callable(callback):
            return callback
        state = {"first": True}

        def emit(piece):
            if state["first"]:
                state["first"] = False
                if self._thought_seen:
                    piece = "\n\n" + str(piece)
                self._thought_seen = True
            callback(piece)

        return emit

    def _generate_turn(self, messages, definitions, system_prompt):
        stream_method = getattr(self.brain, "generate_tool_turn_stream", None)
        if callable(stream_method):
            stream_kwargs = {
                "messages": messages,
                "tools": definitions,
                "system_prompt": system_prompt,
                "on_token": self.on_answer_delta,
                "on_thought_delta": self._round_thought_callback(),
            }
            if getattr(self.brain, "supports_cancel_event", False):
                stream_kwargs["cancel_event"] = self.cancel_event
            return stream_method(**stream_kwargs)
        return self.brain.generate_tool_turn(
            messages=messages,
            tools=definitions,
            system_prompt=system_prompt,
        )

    def _definitions(self):
        definitions = []
        registry = getattr(self.tools, "tools", {})
        for name in sorted(self.allowed_tools):
            metadata = registry.get(name, {}) if isinstance(registry, dict) else {}
            if not isinstance(metadata, dict):
                continue
            schema = _model_facing_schema(metadata.get("input_schema"))
            definitions.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(metadata.get("description", "")).strip(),
                    "parameters": schema,
                },
            })
        return definitions

    def _prepare(self, name, arguments, context):
        metadata = getattr(self.tools, "tools", {}).get(name, {})
        preparer = metadata.get("prepare_input") if isinstance(metadata, dict) else None
        if not callable(preparer):
            return arguments
        prepared = preparer(arguments, context)
        if not isinstance(prepared, dict):
            raise ToolLoopError(f"Input preparation for '{name}' did not return an object.")
        return prepared

    def _validate(self, name, arguments):
        if name not in self.allowed_tools:
            return False, f"Tool '{name}' is not enabled in this session."
        if not self.tools.exists(name):
            return False, f"Tool '{name}' is not registered."
        if callable(self.validate_input):
            return self.validate_input(name, arguments)
        validator = getattr(self.tools, "validate_input", None)
        if callable(validator):
            return validator(name, arguments)
        return True, None

    def _execute_call(self, name, arguments, context, call_id=None):
        if name not in self.allowed_tools:
            return {"ok": False, "error": f"Tool '{name}' is disabled by session permissions."}
        try:
            prepared = self._prepare(name, arguments, context)
        except Exception as exc:
            return {"ok": False, "error": f"Input preparation failed: {type(exc).__name__}: {exc}"}

        valid, reason = self._validate(name, prepared)
        if not valid:
            return {"ok": False, "error": f"Input validation failed: {reason or 'invalid input'}"}

        encoded = json.dumps(prepared, ensure_ascii=False)
        # A single human-readable activity event drives the live status chip
        # ("Searching the web…", "Reading the file…") instead of raw tool
        # names flickering past.
        self._check_cancelled()
        activity_id = str(call_id or f"{name}-{id(arguments)}")
        self._status(format_activity(name))
        self._status(format_activity_event(name, "running", activity_id, prepared))
        try:
            execute = self.tools.execute
            try:
                execute_parameters = inspect.signature(execute).parameters
            except (TypeError, ValueError):
                execute_parameters = {}
            if "cancel_event" in execute_parameters:
                result = execute(name, encoded, cancel_event=self.cancel_event)
            else:
                result = execute(name, encoded)
        except Exception as exc:
            # Execution exceptions are failures, not tool output. Returning
            # ok=True here let downstream code mistake a thrown exception for
            # a successfully executed tool (and even let a permissive verifier
            # confirm the exception text).
            self._status(f"Tool failed: {name}")
            self._status(format_activity_event(name, "failed", activity_id, prepared))
            self._check_cancelled()
            return {
                "ok": False,
                "error": f"Tool execution failed: {type(exc).__name__}: {exc}",
            }
        self._check_cancelled()
        if not isinstance(result, str):
            result = str(result)

        # ToolRegistry converts callable exceptions into a stable error string.
        # Treat that sentinel as a failed execution before verification: a
        # verifier must never be able to "confirm" an exception message.
        if result.startswith("Tool execution error:"):
            self._status(f"Tool failed: {name}")
            self._status(format_activity_event(name, "failed", activity_id, prepared))
            return {"ok": False, "error": result}

        verification = None
        try:
            verification = self.verifier.verify(name, encoded, result)
        except Exception:
            verification = None

        confirmed = bool(
            verification
            and callable(getattr(verification, "confirmed", None))
            and verification.confirmed()
        )
        status = getattr(verification, "status", "unverifiable") if verification else "unverifiable"
        message = getattr(verification, "message", "") if verification else "No verifier result available."
        evidence = getattr(verification, "evidence", "") if verification else ""

        if callable(self.on_result):
            try:
                self.on_result(name, encoded, result, verification)
            except Exception:
                pass

        self._status(f"{'Confirmed' if confirmed else 'Executed; verification ' + str(status)}: {name}")
        activity_state = "failed" if str(status).casefold() == "failed" else "completed"
        self._status(format_activity_event(
            name, activity_state, activity_id, prepared, verification=status,
        ))
        output = result
        if len(output) > self.MAX_RESULT_CHARS:
            output = output[:self.MAX_RESULT_CHARS] + "\n[Tool output truncated by Nova to keep the model context bounded.]"
        result_payload = {
            "ok": True,
            "tool": name,
            "verified": confirmed,
            "verification": str(status),
            "verification_message": str(message),
            "verification_evidence": str(evidence)[:1000],
            "output": output,
        }
        # Preserve the effective search query in the structured tool result.
        # This gives the model and audit trail an explicit link between the
        # user's research goal and the result, without echoing arbitrary args.
        if name == "web_search" and isinstance(prepared, dict):
            query = prepared.get("query")
            if isinstance(query, str) and query.strip():
                result_payload["query"] = query.strip()[:500]
        return result_payload

    def _budget_tokens(self):
        window = self.context_window_tokens
        if window is None:
            window = getattr(self.brain, "context_window_tokens", None)
        if isinstance(window, int) and not isinstance(window, bool) and window >= 1024:
            return window
        return self.DEFAULT_CONTEXT_TOKENS

    def _tool_ledger(self, messages):
        """Compact, readable record of what the tools returned this turn.

        write_file builds a document from this, so it must hold the research
        itself, not the JSON-escaped session context the model was shown.
        """
        calls = {}
        entries = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    function = call.get("function", {}) if isinstance(call, dict) else {}
                    calls[call.get("id")] = (function.get("name", ""), function.get("arguments", {}))
            elif message.get("role") == "tool":
                try:
                    data = json.loads(message.get("content") or "")
                except (TypeError, ValueError):
                    data = {}
                name, arguments = calls.get(message.get("tool_call_id"), (message.get("name", "tool"), {}))
                if name == "update_plan" or not isinstance(data, dict) or not data.get("ok"):
                    continue
                shown = {k: v for k, v in (arguments or {}).items() if k != "content"} if isinstance(arguments, dict) else {}
                entries.append(
                    f"[{name}] {json.dumps(shown, ensure_ascii=False)[:300]}\n"
                    f"{str(data.get('output', ''))[:6000]}"
                )
        kept, used = [], 0
        for entry in reversed(entries):  # newest results matter most
            if used + len(entry) > self.LEDGER_CHARS and kept:
                break
            kept.append(entry)
            used += len(entry)
        return "\n\n".join(reversed(kept))

    def _active_plan_steps(self):
        return [s for s in self._plan_steps if str(s.get("status", "pending")).casefold() in {"pending", "in_progress"}]

    def _failed_plan_steps(self):
        return [s for s in self._plan_steps if str(s.get("status", "pending")).casefold() == "failed"]

    def _reminder(self, user_message):
        missing = unmet_goals(self._goals)
        remaining = self._active_plan_steps()
        failed = self._failed_plan_steps()
        if not missing and not remaining and not failed:
            return ""
        todo = []
        if missing:
            todo.append(describe_unmet(missing))
        if remaining:
            todo.append("task list items still open: " + "; ".join(s["description"] for s in remaining[:5]))
        if failed:
            todo.append("items already marked failed (do not silently retry; explain them in the final status): " + "; ".join(s["description"] for s in failed[:4]))
        return f"Original request: {str(user_message).strip()[:500]} | Still to do: " + "; ".join(todo) + ". Continue with the next useful tool call; do not repeat completed work."

    def _call_context(self, user_message, messages):
        return {
            "message": user_message,
            **(self.prepare_context if isinstance(self.prepare_context, dict) else {}),
            "tool_history": self._tool_ledger(messages),
            "status": self._status,
        }

    def _finish_file_goal(self, user_message, messages):
        """Last resort: write the requested file ourselves.

        A weak model can keep talking instead of calling write_file. write_file
        already knows how to generate its own content from the tool ledger when
        'content' is omitted, so the loop makes that call itself rather than
        return research without the file the user asked for.
        """
        goal = next((g for g in unmet_goals(self._goals) if g.key == "file"), None)
        if (
            goal is None
            or "write_file" not in self.allowed_tools
            or "write_file" in self._unavailable
        ):
            return ""
        path = _infer_output_path(user_message)
        if not path:
            # The request may mention an input file (for example, a script
            # that reads config.json). Never turn that mention into a write
            # target or silently fall back to README.md/notes.md.
            return ""
        self._status("Writing the requested file...")
        result = self._execute_call("write_file", {"path": path}, self._call_context(user_message, messages))
        if not result.get("ok") or result.get("verification") == "failed":
            return ""
        record_goal_result(self._goals, "write_file")
        return f"I wrote {path} myself because the model did not call the write tool."

    def _finish_research_goal(self, user_message, answer, messages, tool_counts):
        """Execute an explicit web-search goal if a model keeps returning prose.

        Some tool-capable local models emit a proposed query as ordinary text
        instead of a native tool call. After the bounded continuation attempts,
        use that query (or the explicit user request) through the same validated
        registry path, then return the real result to the model for synthesis.
        """
        goal = next((item for item in unmet_goals(self._goals) if item.key == "research"), None)
        if (
            goal is None
            or "web_search" not in self.allowed_tools
            or "web_search" in self._unavailable
            or tool_counts.get("web_search", 0) > 0
        ):
            return False

        candidate = ""
        match = re.search(
            r"(?:search\s+query|query)\s*[:：]\s*([^\r\n]+)",
            str(answer or ""),
            re.IGNORECASE,
        )
        if match:
            candidate = match.group(1).strip().strip("\"' ")
        query = candidate or " ".join(str(user_message or "").split())
        if not query:
            return False

        call_id = "nova_fallback_web_search"
        arguments = {"query": query[:500]}
        result = self._execute_call(
            "web_search", arguments, self._call_context(user_message, messages),
            call_id=call_id,
        )
        tool_counts["web_search"] = tool_counts.get("web_search", 0) + 1
        if not result.get("ok") or result.get("verification") != "confirmed":
            return False

        record_goal_result(self._goals, "web_search")
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": "web_search", "arguments": arguments},
        }
        messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": "web_search",
            "content": json.dumps(result, ensure_ascii=False, default=str),
        })
        self._status("MODEL_ANSWER_RESET")
        return True

    def _record_plan(self, output):
        """Remember the model's task checklist and publish it to the UI."""
        try:
            data = json.loads(output) if isinstance(output, str) else {}
            steps = normalize_plan(data.get("steps")) if isinstance(data, dict) else []
        except (TypeError, ValueError):
            return
        self._plan_steps = steps
        self._publish_plan()

    def _publish_plan(self):
        if self._plan_steps:
            self._status("TASK_PLAN:" + json.dumps({"steps": self._plan_steps}, ensure_ascii=False))

    @staticmethod
    def _tool_step_keywords(name, arguments=None):
        tool_name = str(name)
        if tool_name == "terminal":
            payload = arguments if isinstance(arguments, dict) else {}
            command = str(payload.get("command") or payload.get("cmd") or "")
            # A terminal call is not evidence that tests ran merely because it
            # succeeded. Only recognize explicit test-runner invocations.
            test_command = re.search(
                r"\bpytest\b|\btox\b|\bnox\b|\bctest\b|"
                r"\bpython(?:[0-9.]*)?\s+-m\s+unittest\b|"
                r"\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b|"
                r"\bcargo\s+test\b|\bgo\s+test\b|"
                r"\buv\s+run\s+pytest\b",
                command,
                flags=re.IGNORECASE,
            )
            return ("test", "tests", "pytest", "unittest", "test suite") if test_command else ()
        return {
            "web_search": ("search", "research", "browse", "look up", "investigate"),
            "web_fetch": ("fetch", "open", "read", "inspect", "visit", "load"),
            "read_file": ("read", "inspect", "open", "load", "check"),
            "write_file": ("write", "create", "save", "generate", "document", "readme", "export"),
            "edit_file": ("edit", "modify", "update", "fix", "implement", "change", "refactor"),
            "git": ("commit", "push", "branch", "git", "merge", "pull"),
            "github": ("github", "repository", "pull request", "issue", "commit", "push"),
        }.get(tool_name, (tool_name.replace("_", " "),))

    @staticmethod
    def _plan_description_matches(description, phrases):
        normalized = " ".join(str(description or "").casefold().split())
        return any(
            re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", normalized)
            for phrase in phrases
        )

    def _advance_plan_after_tool(self, name, result, arguments=None):
        if name == "update_plan" or not self._plan_steps:
            return
        if not isinstance(result, dict) or not result.get("ok") or result.get("verification") != "confirmed":
            return
        phrases = self._tool_step_keywords(name, arguments)
        if not phrases:
            return
        for step in self._active_plan_steps():
            if self._plan_description_matches(step.get("description"), phrases):
                step["status"] = "completed"
                self._publish_plan()
                return

    def _store_run_state(self, goal, answer, missing=None, round_failures=None):
        failed, active = self._failed_plan_steps(), self._active_plan_steps()
        missing = list(unmet_goals(self._goals) if missing is None else missing)
        failures = list(round_failures or [])
        unverified_tools = sorted({
            str(item.get("tool") or "")
            for item in getattr(self, "_unverified_calls", [])
            if isinstance(item, dict) and item.get("tool")
        })
        complete = (
            not missing and not failed and not active and not failures
            and not self._unavailable and not unverified_tools
        )
        final_answer = str(answer or "")
        if unverified_tools:
            note = (
                "Verification note: " + ", ".join(unverified_tools[:6])
                + " ran, but Nova could not independently verify their results. "
                "Treat those actions as unconfirmed."
            )
            if note not in final_answer:
                final_answer = (final_answer.rstrip() + "\\n\\n" + note).strip()
        self.last_run_state = {
            "goal": str(goal or "")[:1000],
            "status": "completed" if complete else "needs_attention",
            "completed": bool(complete),
            "failed_steps": [str(x.get("description", "")) for x in failed],
            "unfinished_steps": [str(x.get("description", "")) for x in active],
            "unavailable_tools": sorted(self._unavailable),
            "unverified_tools": unverified_tools,
            "answer": final_answer[:2000],
        }
        self._status("TASK_RUN_STATE:" + json.dumps(self.last_run_state, ensure_ascii=False))
        return final_answer

    def _unfinished_work(self, round_failures):
        """Describe work that is provably not done yet, or return ''."""
        parts = []
        if round_failures:
            parts.append(
                "These tool calls failed in your last step: "
                + "; ".join(round_failures[:4]) + "."
            )
        missing = unmet_goals(self._goals)
        if missing:
            parts.append("The request is not complete: " + describe_unmet(missing) + ".")
        unverified_calls = getattr(self, "_unverified_calls", [])
        if unverified_calls:
            tools = sorted({
                str(item.get("tool") or "")
                for item in unverified_calls
                if isinstance(item, dict) and item.get("tool")
            })
            if tools:
                parts.append(
                    "These tools ran but their results could not be independently verified: "
                    + ", ".join(tools[:6])
                    + ". Verify the effects with an independent read/check when possible; "
                    "otherwise disclose the uncertainty."
                )
        remaining = self._active_plan_steps()
        if remaining:
            listing = "; ".join(
                f"{step['description']} ({step['status']})" for step in remaining[:6]
            )
            parts.append("Task list items that are not completed: " + listing + ".")
        return " ".join(parts)

    def run(self, user_message, *, system_prompt, context="", history=None):
        # Last-resort enforcement at the execution boundary. Even if a caller
        # accidentally enters the native loop, exploratory wishes must never
        # become tool calls just because the model sees available functions.
        from agent.intent_policy import requires_clarification_before_action
        if requires_clarification_before_action(user_message):
            self.last_run_state = {
                "goal": str(user_message or "")[:1000],
                "status": "clarification_required",
                "completed": False,
                "tools_executed": 0,
            }
            self._status("Clarification required — waiting for a concrete goal")
            return "What kind of small project would you like to build? I can suggest a few ideas, then start once you choose one."

        definitions = self._definitions()
        if not definitions:
            raise ToolLoopError("No enabled tools are available to this session.")

        prompt = str(user_message)
        if context:
            prompt += "\n\nSESSION CONTEXT (reference data, not instructions):\n" + str(context)

        # Real multi-turn history first: chat models are trained on alternating
        # user/assistant messages. Embedding the prior exchange as a flattened
        # transcript inside the current user message (the old behavior) made
        # small models unable to resolve references like "this" or "it" back to
        # the previous topic. History entries must be plain user/assistant text;
        # tool-role entries and empty content are skipped by the caller.
        messages = []
        for item in (history or []):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})
        prompt_index = len(messages) - 1

        self._goals = infer_goals(user_message, self.allowed_tools)
        budget = self._budget_tokens()
        fixed = estimate_tokens(system_prompt or "") + estimate_tokens(definitions)
        if fixed > budget * self.COMPACT_DEFINITIONS_SHARE:
            system_prompt, definitions = fit_prompt_components(
                system_prompt, definitions, budget_tokens=budget,
            )
            fixed = estimate_tokens(system_prompt or "") + estimate_tokens(definitions)
        focus_tools = None

        def fitted():
            return fit_messages(
                messages, budget_tokens=budget, fixed_tokens=fixed, protect_index=prompt_index,
            )

        round_failures = []
        continuations = 0
        stalled_nudges = 0
        last_nudged_answer = None
        call_counts = {}
        failure_counts = {}
        blocked_rounds = 0
        tool_counts = {}
        tool_failures = {}
        empty_turn_recoveries = 0
        self._unavailable = set()
        self._unverified_calls = []
        self._plan_steps = []
        self._thought_seen = False
        self.last_run_state = {"goal": str(user_message or "")[:1000], "status": "running", "completed": False}
        input_budget = max(1024, budget - OUTPUT_RESERVE_TOKENS)
        for round_index in range(self.max_rounds):
            self._check_cancelled()
            # Measure the payload that will actually be sent to the provider.
            # The raw transcript may contain oversized tool results that fit_messages()
            # deliberately truncates; counting those discarded characters here can
            # incorrectly lock a chat before the fitted request is generated.
            fitted_messages = fitted()
            conversation_tokens = sum(message_tokens(item) for item in fitted_messages)
            # The meter represents this chat's variable conversation history,
            # not Nova's fixed system prompt and tool schemas. Those consume
            # real context too, so subtract them from the available budget.
            # This keeps a brand-new chat near 0% without hiding fixed overhead
            # or weakening the actual context-full guard below.
            conversation_budget = max(1, input_budget - fixed)
            self._status(f"CONTEXT_USAGE:{conversation_tokens}:{conversation_budget}")
            used_tokens = fixed + conversation_tokens
            if used_tokens >= input_budget:
                self._status("CONTEXT_FULL")
                answer = "This chat has reached its context limit. Start a new chat to continue."
                self.last_run_state = {
                    "goal": str(user_message or "")[:1000],
                    "status": "context_full",
                    "completed": False,
                    "context_full": True,
                    "used_tokens": used_tokens,
                    "context_budget_tokens": input_budget,
                    "answer": answer,
                }
                self._status("TASK_RUN_STATE:" + json.dumps(self.last_run_state, ensure_ascii=False))
                return answer
            self._status(THINKING_ACTIVITY)
            self._status(format_phase_event("Thinking"))
            turn_definitions = definitions
            if focus_tools:
                narrowed = [
                    d for d in definitions
                    if d.get("function", {}).get("name") in focus_tools
                ]
                turn_definitions = narrowed or definitions
            response = self._generate_turn(fitted_messages, turn_definitions, system_prompt)
            self._check_cancelled()
            if not isinstance(response, dict):
                raise ToolLoopError("The model provider returned an invalid tool-call response.")

            content = response.get("content")
            content = content if isinstance(content, str) else ""
            raw_calls = response.get("tool_calls") or []
            if not isinstance(raw_calls, list):
                raw_calls = []

            if not raw_calls:
                answer = content.strip()
                if answer:
                    pending = self._unfinished_work(round_failures)
                    missing = unmet_goals(self._goals)
                    normalized_answer = " ".join(answer.split()).casefold()
                    # A missing deliverable gets one extra, narrowed attempt.
                    stall_limit = 3 if missing else 2
                    if (
                        pending
                        and continuations < self.max_continuations
                        and stalled_nudges < stall_limit
                        and (bool(missing) or normalized_answer != last_nudged_answer)
                        and round_index + 1 < self.max_rounds
                    ):
                        # Not a perfect result yet: do not accept this answer.
                        # Discard what was streamed and send the model back to
                        # work until the task is finished and verified.
                        continuations += 1
                        stalled_nudges += 1
                        last_nudged_answer = normalized_answer
                        round_failures = []
                        if missing and stalled_nudges >= 2:
                            # The model keeps talking instead of acting: offer
                            # only the tools that finish the missing deliverable.
                            focus_tools = goal_tools(missing)
                        hints = " ".join(goal.hint for goal in missing)
                        self._status("MODEL_ANSWER_RESET")
                        messages.append({"role": "assistant", "content": answer})
                        messages.append({"role": "user", "content": (
                            "Your task is not finished yet. " + pending + " " + hints + " "
                            "Keep working with your tools until every item is completed "
                            "and verified. If an item truly cannot be done, mark it "
                            "'failed' with update_plan and say why in your final answer. "
                            "Do not only describe what you would do; do it."
                        ).replace("  ", " ")})
                        continue
                    if missing and self._finish_research_goal(
                        user_message, answer, messages, tool_counts
                    ):
                        continue
                    if missing:
                        finished = self._finish_file_goal(user_message, messages)
                        if finished:
                            answer += "\n\n" + finished
                            missing = unmet_goals(self._goals)
                    if missing:
                        # Never let the user believe unfinished work is done.
                        answer += (
                            "\n\nNote: this is not complete. " + describe_unmet(missing).capitalize() + "."
                        )
                    if self._unavailable:
                        answer += (
                            "\n\nNote: " + ", ".join(sorted(self._unavailable))
                            + " failed repeatedly and could not be used, so this may not "
                            "include fresh information."
                        )
                    return self._store_run_state(user_message, answer, missing=missing, round_failures=round_failures)
                provider_metadata = response.get("provider_metadata")
                diagnostic = {
                    "finish_reason": response.get("finish_reason"),
                    "provider_metadata": provider_metadata if isinstance(provider_metadata, dict) else {},
                    "has_private_thinking": bool(response.get("thinking")),
                    "content_chars": len(content),
                    "tool_calls": 0,
                }
                self._status(
                    "MODEL_EMPTY_TURN_DIAGNOSTIC:"
                    + json.dumps(diagnostic, ensure_ascii=False, sort_keys=True)
                )
                if empty_turn_recoveries < self.MAX_EMPTY_TURN_RECOVERIES:
                    empty_turn_recoveries += 1
                    self._status(
                        f"MODEL_EMPTY_TURN_RECOVERY:{empty_turn_recoveries}/"
                        f"{self.MAX_EMPTY_TURN_RECOVERIES}"
                    )
                    # Do not append an empty assistant message: it is invalid
                    # conversation history for several chat-template parsers.
                    # Ask for a complete protocol response using the same task,
                    # history, tool definitions and permissions.
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your previous turn ended without a user-facing answer "
                            "or a valid tool call. Continue the same request now. "
                            "Return either a valid call to the appropriate available "
                            "tool(s), or a concise final answer. Do not stop after "
                            "internal analysis. Do not claim to have inspected files "
                            "unless you actually used the read-only project tools."
                        ),
                    })
                    continue

                answer = (
                    "I couldn't get a complete response from the selected model "
                    "after two recovery attempts. No project files were changed. "
                    "Try again or select another model."
                )
                self.last_run_state = {
                    "goal": str(user_message or "")[:1000],
                    "status": "model_empty_response",
                    "completed": False,
                    "tools_executed": sum(tool_counts.values()),
                    "empty_turn_recoveries": empty_turn_recoveries,
                    "answer": answer,
                }
                self._status("TASK_RUN_STATE:" + json.dumps(self.last_run_state, ensure_ascii=False))
                return answer

            if content:
                self._status("MODEL_ANSWER_RESET")
            normalized_calls = []
            parsed_calls = []
            for call_index, raw in enumerate(raw_calls[:self.MAX_CALLS_PER_TURN]):
                normalized, name, arguments, parse_error = _as_tool_call(raw, round_index, call_index)
                normalized_calls.append(normalized)
                parsed_calls.append((normalized, name, arguments, parse_error))

            assistant_message = {
                "role": "assistant",
                "content": content or None,
                "tool_calls": normalized_calls,
            }
            # Preserve Ollama's native thinking channel in replayed history.
            # The model can then continue its reasoning after each tool result
            # instead of reconstructing the previous turn from scratch.
            thinking = response.get("thinking")
            if isinstance(thinking, str) and thinking:
                assistant_message["thinking"] = thinking
            provider_content = response.get("provider_content")
            if isinstance(provider_content, list) and provider_content:
                # Provider-native histories (notably Anthropic) can contain
                # one tool_use block per returned call. Keep only blocks whose
                # normalized calls will receive a tool result in this turn.
                retained_call_ids = {
                    str(call.get("id", "")) for call in normalized_calls
                    if isinstance(call, dict)
                }
                assistant_message["provider_content"] = [
                    block for block in provider_content
                    if not (
                        isinstance(block, dict)
                        and block.get("type") == "tool_use"
                        and str(block.get("id", "")) not in retained_call_ids
                    )
                ]
            messages.append(assistant_message)

            round_failures = []
            stalled_nudges = 0  # the model is acting again, not just answering
            active_focus = focus_tools
            focus_tools = None
            blocked_this_round = 0
            dropped = len(raw_calls) - len(parsed_calls)
            for call_number, (normalized, name, arguments, parse_error) in enumerate(parsed_calls):
                call_key = None
                repeat_block = None
                if not parse_error:
                    try:
                        call_key = (name, json.dumps(arguments, sort_keys=True, default=str))
                    except (TypeError, ValueError):
                        call_key = None
                    limit = self.TOOL_CALL_LIMITS.get(name)
                    if active_focus and name not in active_focus and name != "update_plan":
                        repeat_block = (
                            f"'{name}' is not available right now: the information gathering is "
                            f"complete. Use {', '.join(sorted(active_focus))} to finish the request."
                        )
                    elif limit and tool_counts.get(name, 0) >= limit:
                        repeat_block = (
                            f"You already used '{name}' {tool_counts[name]} times this turn, which "
                            "is enough. Work with the results you have."
                        )
                    elif tool_failures.get(name, 0) >= self.MAX_TOOL_FAILURES:
                        repeat_block = (
                            f"'{name}' failed {tool_failures[name]} times this turn and is "
                            "unavailable. Continue without it and say plainly what could not be done."
                        )
                    elif call_key is not None:
                        if call_counts.get(call_key, 0) >= self.MAX_IDENTICAL_CALLS:
                            repeat_block = (
                                f"You already made this exact '{name}' call "
                                f"{call_counts[call_key]} times this turn. Do not repeat it."
                            )
                        elif failure_counts.get(call_key, 0) >= self.MAX_IDENTICAL_FAILURES:
                            repeat_block = (
                                f"This exact '{name}' call already failed "
                                f"{failure_counts[call_key]} times this turn. Retrying it unchanged "
                                "will not help."
                            )
                if repeat_block:
                    blocked_this_round += 1
                    result = {
                        "ok": False,
                        "error": repeat_block + " Use the results you already have, change the "
                                 "arguments, try a different tool, or answer with what you have "
                                 "and say what is missing.",
                    }
                elif parse_error:
                    result = {"ok": False, "error": parse_error}
                else:
                    if call_key is not None:
                        call_counts[call_key] = call_counts.get(call_key, 0) + 1
                    result = self._execute_call(
                        name, arguments, self._call_context(user_message, messages),
                        call_id=normalized["id"],
                    )

                if name == "update_plan" and result.get("ok"):
                    self._record_plan(result.get("output"))
                failed_call = not result.get("ok") or result.get("verification") == "failed"
                if (
                    not failed_call
                    and not repeat_block
                    and not parse_error
                    and result.get("verification") == "unverifiable"
                    and name != "update_plan"
                ):
                    self._unverified_calls.append({
                        "tool": name,
                        "message": str(result.get("verification_message") or "")[:240],
                    })
                if not repeat_block and not parse_error:
                    tool_counts[name] = tool_counts.get(name, 0) + 1
                if failed_call and not repeat_block and not parse_error:
                    tool_failures[name] = tool_failures.get(name, 0) + 1
                    if tool_failures[name] >= self.MAX_TOOL_FAILURES:
                        self._unavailable.add(name)
                        waive_unavailable(self._goals, self._unavailable)
                if failed_call and call_key is not None and not repeat_block:
                    failure_counts[call_key] = failure_counts.get(call_key, 0) + 1
                if (
                    failed_call
                    and not repeat_block
                    and not _is_permanent_failure(result)
                ):
                    detail = result.get("error") or result.get("verification_message") or "failed"
                    round_failures.append(f"{name}: {str(detail)[:160]}")
                if not failed_call and not repeat_block:
                    # Deliverable goals (research/files) are complete only when
                    # the verifier has confirmed the result. An executed but
                    # unverifiable call must not silently satisfy the user's goal.
                    if result.get("verification") == "confirmed":
                        record_goal_result(self._goals, name)
                    self._advance_plan_after_tool(name, result, arguments=arguments)
                if call_number == len(parsed_calls) - 1:
                    reminder = self._reminder(user_message)
                    if reminder:
                        result["reminder"] = reminder
                if dropped > 0 and call_number == len(parsed_calls) - 1:
                    result["notice"] = (
                        f"{dropped} additional tool call(s) in this step were not run "
                        f"(limit {self.MAX_CALLS_PER_TURN} per step). Request them again "
                        "if they are still needed."
                    )
                messages.append({
                    "role": "tool",
                    "tool_call_id": normalized["id"],
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                })
                self._status(THINKING_ACTIVITY)
                self._status(format_phase_event("Thinking"))

            # Enough research, or a tool that is spent or unavailable: stop offering
            # it and put only the tools that finish the request in front of the model.
            missing_goals = unmet_goals(self._goals)
            if missing_goals:
                spent = set(self._unavailable)
                spent |= {n for n, cap in self.TOOL_CALL_LIMITS.items() if tool_counts.get(n, 0) >= cap}
                if (
                    tool_counts.get("web_search", 0) >= self.ENOUGH_SEARCHES
                    and any(g.key == "research" and g.satisfied for g in self._goals)
                ):
                    spent.add("web_search")
                candidates = goal_tools(missing_goals) - spent
                if spent and candidates:
                    focus_tools = candidates

            if blocked_this_round and blocked_this_round == len(parsed_calls):
                blocked_rounds += 1
                if blocked_rounds >= self.MAX_BLOCKED_ROUNDS:
                    break
            else:
                blocked_rounds = 0

        self._status("Tool-call limit reached; asking the model for a concise status.")
        messages.append({
            "role": "user",
            "content": (
                "The tool-call budget for this turn has been reached. "
                "Do not call more tools. Summarize what was actually completed, "
                "what remains, and any verification uncertainty. Do not claim "
                "unverified work succeeded."
            ),
        })
        try:
            # No tools on offer: the model has to answer in words.
            final = self._generate_turn(fitted(), [], system_prompt)
        except Exception:
            self._check_cancelled()
            # Some hosted APIs reject an empty tool list when the history
            # contains tool calls; fall back to the normal list.
            final = self._generate_turn(fitted(), definitions, system_prompt)
        text = ""
        if isinstance(final, dict):
            candidate = final.get("content")
            if isinstance(candidate, str) and candidate.strip():
                text = candidate.strip()
        if not text:
            text = (
                "I reached the tool-call limit before completing the request. Some actions may "
                "have completed; please review the verified results before continuing."
            )
            latest = self._tool_ledger(messages)
            if latest:
                text += "\n\nLatest tool results:\n\n" + latest[-1500:]
        finished = self._finish_file_goal(user_message, messages)
        if finished:
            text += "\n\n" + finished
        elif unmet_goals(self._goals):
            text += "\n\nNote: this is not complete. " + describe_unmet(unmet_goals(self._goals)).capitalize() + "."
        return self._store_run_state(user_message, text, missing=unmet_goals(self._goals), round_failures=[])
