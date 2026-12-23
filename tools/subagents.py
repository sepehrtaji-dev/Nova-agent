"""Isolated child-agent delegation with per-invocation state and approval."""
from __future__ import annotations

import json
import threading
import uuid

from agent.cancellation import GenerationCancelled


class SubagentTool:
    """Run bounded child NovaCore instances without sharing run state."""

    def __init__(self):
        # Protect only the short-lived invocation-context map. Child execution
        # itself is never serialized, so independent chats/tabs can delegate.
        self._contexts_lock = threading.Lock()
        self._contexts = {}

    def prepare_input(self, arguments, context):
        payload = dict(arguments or {})
        context = context if isinstance(context, dict) else {}
        token = uuid.uuid4().hex
        invocation = {
            "parent_access": dict(context.get("parent_access") or {}),
            "parent_effort": str(context.get("parent_effort", "medium") or "medium"),
            "cancel_event": context.get("cancel_event"),
            "approval_callback": context.get("approval_callback"),
        }
        with self._contexts_lock:
            self._contexts[token] = invocation
            # Defensive bound in case an upstream validation failure prevents
            # run() from consuming a prepared invocation.
            while len(self._contexts) > 256:
                self._contexts.pop(next(iter(self._contexts)))
        payload["_context_token"] = token
        return payload

    def run(self, input_json):
        try:
            payload = json.loads(input_json) if isinstance(input_json, str) else dict(input_json or {})
        except (TypeError, ValueError):
            return json.dumps({"status": "failed", "error": "Subagent input must be valid JSON."})

        prompt = str(payload.get("task", "") or "").strip()
        if not prompt:
            return json.dumps({"status": "failed", "error": "A non-empty subtask is required."})
        if len(prompt) > 6000:
            return json.dumps({"status": "failed", "error": "Subtask exceeds the 6000-character limit."})

        token = str(payload.get("_context_token", "") or "")
        with self._contexts_lock:
            invocation = self._contexts.pop(token, {}) if token else {}
        parent_access = invocation.get("parent_access", {})
        cancel_event = invocation.get("cancel_event")
        approval_callback = invocation.get("approval_callback")

        try:
            if cancel_event is not None and cancel_event.is_set():
                return json.dumps({"status": "cancelled", "error": "The parent request was stopped."})

            # No implicit inheritance: the UI must explicitly approve this
            # delegation. The callback returns the exact capabilities approved.
            enabled_capabilities = sorted(
                name for name, enabled in parent_access.items()
                if isinstance(name, str) and enabled
            )
            if not callable(approval_callback):
                return json.dumps({
                    "status": "failed",
                    "error": "Subagent delegation requires explicit user approval.",
                })
            approval = approval_callback(prompt, enabled_capabilities)
            if not isinstance(approval, dict) or approval.get("approved") is not True:
                return json.dumps({"status": "failed", "error": "Subagent delegation was not approved."})

            approved_capabilities = set(approval.get("capabilities") or [])
            if not approved_capabilities.issubset(set(enabled_capabilities)):
                return json.dumps({
                    "status": "failed",
                    "error": "Approval included capabilities that the parent does not have.",
                })

            if cancel_event is not None and cancel_event.is_set():
                return json.dumps({"status": "cancelled", "error": "The parent request was stopped."})

            from agent.core import NovaCore
            child = NovaCore()
            # First disable every child default, then enable only the exact
            # subset the user approved for this delegation.
            child_access = {
                name: False for name in (child.get_access() or {})
                if isinstance(name, str)
            }
            child_access.update({
                name: name in approved_capabilities
                for name in parent_access
                if isinstance(name, str)
            })
            child.set_access(**child_access)

            # A child cannot recursively delegate, regardless of its manifest.
            child.tools.tools.pop("spawn_subagent", None)
            setter = getattr(child.brain, "set_effort", None)
            if callable(setter):
                setter(str(invocation.get("parent_effort", "medium")))
            child.cancel_event = cancel_event
            result = child.ask(
                "You are a delegated subagent. Complete only this isolated subtask. "
                "Return a concise, factual result with evidence and any limitations.\n\n"
                "SUBTASK:\n" + prompt
            )
            if cancel_event is not None and cancel_event.is_set():
                return json.dumps({"status": "cancelled", "error": "The parent request was stopped."})
            result_text = str(result or "")[:20000]
            child_state = getattr(child, "execution_state", None)
            run_state = (
                child_state.get("last_run_state")
                if isinstance(child_state, dict) else None
            )
            if isinstance(run_state, dict):
                completed = bool(run_state.get("completed")) and run_state.get("status") == "completed"
                completion_basis = "child_run_state"
            else:
                # A child that answered conversationally without entering a
                # tool task has completed an answer-only subtask.
                completed = bool(result_text.strip())
                completion_basis = "answer_only"
            return json.dumps({
                "status": "completed" if completed else "needs_attention",
                "completed": completed,
                "completion_basis": completion_basis,
                "run_state": run_state if isinstance(run_state, dict) else None,
                "result": result_text,
            }, ensure_ascii=False)
        except GenerationCancelled:
            return json.dumps({"status": "cancelled", "error": "The parent request was stopped."})
        except Exception as exc:
            # A failed child is a tool result, not a fatal parent-agent error.
            return json.dumps({
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }, ensure_ascii=False)
