"""Backend-native, capability-aware controls for thinking and effort."""
from __future__ import annotations

from model.capabilities import supported_effort_levels


class EffortAwareBrain:
    """Apply selected model-native effort without guessing unsupported options."""

    supports_cancel_event = True

    def __init__(self, brain, effort="medium"):
        self.brain = brain
        self.effort = "medium"
        self.thinking_enabled = False
        self._capabilities_override = None
        self.set_effort(effort)

    def __getattr__(self, name):
        return getattr(self.brain, name)

    def get_model_capabilities(self):
        if isinstance(self._capabilities_override, dict):
            return dict(self._capabilities_override)
        getter = getattr(self.brain, "get_model_capabilities", None)
        if callable(getter):
            try:
                value = getter()
                if isinstance(value, dict):
                    return dict(value)
            except Exception:
                pass
        return {
            "supports_thinking": False,
            "effort_levels": (),
            "supports_effort": False,
            "can_disable_thinking": True,
            "summary_channel": False,
            "source": "unknown",
        }

    def set_model_capabilities(self, capabilities):
        if not isinstance(capabilities, dict):
            capabilities = {}
        if capabilities.get("probe_error"):
            # A transient probe failure is not a capability result. Drop the
            # wrapper override and let the backend's live getter be retried.
            self._capabilities_override = None
            return
        self._capabilities_override = dict(capabilities)
        setter = getattr(self.brain, "set_model_capabilities", None)
        if callable(setter):
            setter(dict(capabilities))
        if not capabilities.get("supports_thinking"):
            self.thinking_enabled = False
        levels = supported_effort_levels(capabilities)
        if levels and not capabilities.get("probe_error") and self.effort not in {"off", *levels}:
            default = str(capabilities.get("default_effort") or "").casefold()
            self.effort = default if default in levels else ("medium" if "medium" in levels else levels[0])

    def supports_thinking(self):
        return bool(self.get_model_capabilities().get("supports_thinking"))

    def set_thinking_enabled(self, enabled):
        # The UI toggle is not allowed to force an unsupported parameter onto
        # an unknown or non-reasoning model.
        self.thinking_enabled = bool(enabled) and self.supports_thinking()

    def set_effort(self, effort):
        value = str(effort or "medium").strip().casefold()
        # NovaCode is a product preset whose provider-native effort is high.
        if value == "novacode":
            value = "high"
        levels = supported_effort_levels(self.get_model_capabilities())
        if value == "off":
            self.effort = "off"
        elif not levels:
            # Unknown or unadvertised capabilities must not erase the user's
            # selection. The adapters below still omit unsupported effort
            # parameters until a concrete capability set is available.
            self.effort = value
        elif value in levels:
            self.effort = value
        else:
            default = str(self.get_model_capabilities().get("default_effort") or "").casefold()
            self.effort = default if default in levels else ("medium" if "medium" in levels else levels[0])

    def _think_value(self):
        capabilities = self.get_model_capabilities()
        if not capabilities.get("supports_thinking") or not self.thinking_enabled:
            return False
        resolver = getattr(self.brain, "think_value_for_effort", None)
        if callable(resolver):
            try:
                # A binary-thinking model has no effort enum. Ask its adapter
                # for the native enabled value rather than mapping "off" to
                # think=False (the UI toggle is the independent on/off switch).
                levels = supported_effort_levels(capabilities)
                selected = self.effort if self.effort in levels else "medium"
                value = resolver(selected)
            except Exception:
                value = None
            if isinstance(value, (bool, str)):
                return value
            return True
        return True

    def _remote_options(self, options):
        result = dict(options or {})
        capabilities = self.get_model_capabilities()
        supports_thinking = bool(capabilities.get("supports_thinking"))
        allowed_levels = supported_effort_levels(capabilities)
        always_on = supports_thinking and not capabilities.get("can_disable_thinking", True)
        result["show_reasoning"] = bool(
            self.thinking_enabled and capabilities.get("summary_channel")
        )
        result.pop("reasoning_effort", None)
        result.pop("effort", None)
        # Effort selects the model's inference depth. Think controls whether a
        # provider-labelled summary is surfaced; it must not silently erase the
        # user's chosen depth on providers where reasoning is always available.
        if supports_thinking and self.effort != "off" and self.effort in allowed_levels:
            from model.anthropic import AnthropicBrain
            if isinstance(self.brain, AnthropicBrain):
                result["effort"] = self.effort
            else:
                result["reasoning_effort"] = self.effort
        # Binary-only remote reasoning providers receive no invented effort field.
        return result

    @property
    def supports_tool_calls(self):
        capabilities = self.get_model_capabilities()
        advertised = capabilities.get("supports_tool_calls")
        if advertised is not None:
            return bool(advertised)
        backend_support = getattr(self.brain, "supports_tool_calls", None)
        if callable(backend_support):
            try:
                value = backend_support()
                if value is not None:
                    return bool(value)
            except Exception:
                pass
        return callable(getattr(self.brain, "generate_tool_turn", None))

    def generate_tool_turn(self, messages, tools, system_prompt=None, options=None):
        method = getattr(self.brain, "generate_tool_turn", None)
        if not callable(method):
            raise NotImplementedError("The configured model backend does not support native tool calls.")
        from model.remote import OpenAICompatibleBrain
        from model.anthropic import AnthropicBrain
        if isinstance(self.brain, (OpenAICompatibleBrain, AnthropicBrain)):
            return method(
                messages=messages,
                tools=tools,
                system_prompt=system_prompt,
                options=self._remote_options(options),
            )
        return method(
            messages=messages,
            tools=tools,
            system_prompt=system_prompt,
            options=options,
            think=self._think_value(),
        )

    def generate_tool_turn_stream(
        self, messages, tools, system_prompt=None, options=None,
        on_token=None, on_thought_delta=None, cancel_event=None,
    ):
        method = getattr(self.brain, "generate_tool_turn_stream", None)
        if callable(method):
            from model.remote import OpenAICompatibleBrain
            from model.anthropic import AnthropicBrain
            if isinstance(self.brain, (OpenAICompatibleBrain, AnthropicBrain)):
                return method(
                    messages=messages,
                    tools=tools,
                    system_prompt=system_prompt,
                    options=self._remote_options(options),
                    on_token=on_token,
                    on_thought_delta=on_thought_delta,
                    cancel_event=cancel_event,
                )
            return method(
                messages=messages,
                tools=tools,
                system_prompt=system_prompt,
                options=options,
                think=self._think_value(),
                on_token=on_token,
                on_thought_delta=on_thought_delta,
                cancel_event=cancel_event,
            )
        result = self.generate_tool_turn(messages, tools, system_prompt, options)
        if callable(on_token) and isinstance(result, dict) and result.get("content"):
            on_token(result["content"])
        if callable(on_thought_delta) and isinstance(result, dict) and result.get("thinking"):
            on_thought_delta(result["thinking"])
        return result

    def generate(self, prompt, system_prompt=None, json_mode=False, options=None):
        from model.remote import OpenAICompatibleBrain
        from model.anthropic import AnthropicBrain
        if isinstance(self.brain, (OpenAICompatibleBrain, AnthropicBrain)):
            return self.brain.generate(
                prompt, system_prompt=system_prompt, json_mode=json_mode,
                options=self._remote_options(options),
            )
        return self.brain.generate(
            prompt, system_prompt=system_prompt, json_mode=json_mode,
            options=options, think=self._think_value(),
        )

    def generate_stream(
        self, prompt, on_token, system_prompt=None, json_mode=False, options=None,
        on_thought_delta=None, cancel_event=None,
    ):
        from model.remote import OpenAICompatibleBrain
        from model.anthropic import AnthropicBrain
        stream = getattr(self.brain, "generate_stream", None)
        if not callable(stream):
            result = self.generate(
                prompt, system_prompt=system_prompt,
                json_mode=json_mode, options=options,
            )
            if callable(on_token):
                on_token(result)
            return result
        if isinstance(self.brain, OpenAICompatibleBrain):
            return stream(
                prompt, on_token, system_prompt=system_prompt, json_mode=json_mode,
                options=self._remote_options(options), on_thought_delta=on_thought_delta,
                cancel_event=cancel_event,
            )
        if isinstance(self.brain, AnthropicBrain):
            return stream(
                prompt, on_token, system_prompt=system_prompt, json_mode=json_mode,
                options=self._remote_options(options),
                on_thought_delta=on_thought_delta if self.thinking_enabled else None,
                cancel_event=cancel_event,
            )
        return stream(
            prompt, on_token, system_prompt=system_prompt, json_mode=json_mode,
            options=options,
            think=self._think_value(),
            on_thought_delta=on_thought_delta,
            cancel_event=cancel_event,
        )
