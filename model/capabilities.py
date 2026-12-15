"""Model capability detection shared by desktop UI and provider adapters.

Only explicitly advertised or documented model capabilities are enabled. Unknown
remote model IDs remain conservative instead of receiving speculative parameters.
"""
from __future__ import annotations

import re

EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_LABELS = {
    "none": "None",
    "minimal": "Minimal",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "Extra high",
    "max": "Max",
}


def _field(value, name, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _result(*, supports_thinking=False, effort_levels=(), source="unknown",
            can_disable_thinking=True, summary_channel=False, default_effort=None,
            supports_tool_calls=None):
    levels = tuple(value for value in EFFORT_ORDER if value in set(effort_levels))
    default = str(default_effort or "").strip().casefold()
    if default not in levels:
        default = "medium" if "medium" in levels else (levels[0] if levels else None)
    return {
        "supports_thinking": bool(supports_thinking),
        "effort_levels": levels,
        "supports_effort": bool(levels),
        "default_effort": default,
        "can_disable_thinking": bool(can_disable_thinking),
        "summary_channel": bool(summary_channel),
        "supports_tool_calls": (
            bool(supports_tool_calls) if supports_tool_calls is not None else None
        ),
        "source": str(source),
    }


def ollama_model_capabilities(info):
    """Parse Ollama /api/show thinking.values and capabilities metadata."""
    probe_error = _field(info, "probe_error", None)
    advertised = _field(info, "capabilities", None)
    tool_support = None
    if isinstance(advertised, (list, tuple, set)):
        advertised_names = {str(value).strip().casefold() for value in advertised}
        tool_support = "tools" in advertised_names
    metadata = _field(info, "thinking", {}) or {}
    values = _field(metadata, "values", None)
    if isinstance(values, (list, tuple)):
        named = {
            str(value).strip().casefold()
            for value in values
            if isinstance(value, str) and str(value).strip()
        }
        levels = named.intersection(EFFORT_ORDER)
        advertised_true = any(value is True for value in values)
        # Boolean [False, True] metadata describes a binary toggle; a list
        # containing only [False] explicitly says this model cannot think.
        supports = bool(levels or advertised_true)
        can_disable = any(value is False for value in values)
        default = _field(metadata, "default", None)
        result = _result(
            supports_thinking=supports,
            effort_levels=levels,
            source="ollama:/api/show",
            can_disable_thinking=can_disable,
            summary_channel=supports,
            default_effort=default,
            supports_tool_calls=tool_support,
        )
        if probe_error:
            result["probe_error"] = str(probe_error)
        return result

    capabilities = _field(info, "capabilities", []) or []
    supports = any(str(value).strip().casefold() == "thinking" for value in capabilities)
    result = _result(
        supports_thinking=supports,
        source="ollama:/api/show",
        can_disable_thinking=False,
        summary_channel=supports,
        supports_tool_calls=tool_support,
    )
    if probe_error:
        result["probe_error"] = str(probe_error)
    return result


def anthropic_model_capabilities(model):
    """Known Anthropic Messages API thinking/effort support by model ID.

    The Anthropic Models listing does not publish per-model effort enums. This
    table mirrors the current official thinking/effort model matrix; unknown
    aliases and legacy manual-thinking models stay disabled.
    """
    name = str(model or "").strip().casefold().split("/")[-1]
    if not name.startswith("claude-"):
        return _result(source="anthropic:model-id")

    always_on_prefixes = (
        "claude-fable-5-2", "claude-mythos-5-2",
        "claude-fable-5-1", "claude-mythos-5-1",
        "claude-fable-5", "claude-mythos-5",
        "claude-opus-5-5",
    )
    always_on = any(name == prefix or name.startswith(prefix + "-")
                    for prefix in always_on_prefixes)

    five_level = (
        "claude-fable-5-2", "claude-mythos-5-2",
        "claude-fable-5-1", "claude-mythos-5-1",
        "claude-fable-5", "claude-mythos-5",
        "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
        "claude-opus-5", "claude-sonnet-5",
        "claude-opus-4-8", "claude-opus-4-7",
    )
    if any(name == prefix or name.startswith(prefix + "-") for prefix in five_level):
        # Claude's documented adaptive-effort enum is low/medium/high/xhigh/max.
        # "none" is an OpenAI-specific value and must never leak into this menu.
        levels = ("low", "medium", "high", "xhigh", "max")
    elif name.startswith(("claude-opus-4-6", "claude-sonnet-4-6")):
        # max is documented for 4.6; xhigh is not.
        levels = ("low", "medium", "high", "max")
    else:
        return _result(source="anthropic:model-id")

    default_effort = (
        "high"
        if name.startswith((
            "claude-fable-", "claude-mythos-", "claude-sonnet-5-5",
            "claude-opus-5", "claude-sonnet-5",
        ))
        else "medium"
    )
    if name.startswith(("claude-opus-5-5", "claude-haiku-5-5")):
        default_effort = "medium"
    return _result(
        supports_thinking=True,
        effort_levels=levels,
        default_effort=default_effort,
        source="anthropic:official-model-matrix",
        can_disable_thinking=not always_on,
        summary_channel=True,
    )

def openai_compatible_model_capabilities(model, supported_parameters=None, base_url=""):
    """Resolve remote reasoning support without guessing a generic enum.

    OpenAI-compatible /models endpoints may advertise that a parameter exists
    without publishing its allowed values. In that case Think can be enabled,
    but an effort slider is not fabricated. Exact effort enums are supplied
    only for model IDs documented by the provider.
    """
    name = str(model or "").strip().casefold()
    params = {
        str(value).strip().casefold()
        for value in (supported_parameters or [])
        if isinstance(value, str) and str(value).strip()
    }
    short_name = name.split("/")[-1]

    documented_levels = {
        # Exact model-page enums. Never add unsupported values such as
        # "none" or "minimal" to a model which rejects them.
        "gpt-6.3-astra": ("low", "medium", "high", "xhigh", "max"),
        "gpt-6.2-astra": ("low", "medium", "high", "xhigh", "max"),
        "gpt-6.2-sol": ("low", "medium", "high", "xhigh", "max"),
        "gpt-6.1-sol": ("low", "medium", "high", "xhigh", "max"),
        "gpt-6.1-terra": ("none", "low", "medium", "high", "xhigh", "max"),
        "gpt-6-sol": ("none", "low", "medium", "high", "xhigh", "max"),
        "gpt-6-luna": ("none", "low", "medium", "high", "xhigh", "max"),
        "gpt-5.6": ("none", "low", "medium", "high", "xhigh", "max"),
        "gpt-5.5": ("none", "low", "medium", "high", "xhigh"),
    }
    for model_id, levels in documented_levels.items():
        if short_name == model_id or short_name.startswith(model_id + "-"):
            return _result(
                supports_thinking=True,
                effort_levels=levels,
                default_effort="medium",
                source="openai:official-model-documentation",
                can_disable_thinking="none" in levels,
                # Chat Completions does not guarantee a user-facing summary
                # channel. Do not treat raw reasoning tokens as display data.
                summary_channel=False,
            )

    if "reasoning_effort" in params:
        return _result(
            supports_thinking=True,
            source="remote:/models.supported_parameters",
            can_disable_thinking=True,
            summary_channel=bool({"reasoning", "include_reasoning", "reasoning_summary"} & params),
        )
    if {"reasoning", "include_reasoning"} & params:
        return _result(
            supports_thinking=True,
            source="remote:/models.supported_parameters",
            can_disable_thinking=True,
            summary_channel=bool({"reasoning", "include_reasoning", "reasoning_summary"} & params),
        )

    # Other model families are enabled only when the endpoint itself declares
    # reasoning support in its model metadata.
    return _result(source="remote:model-capabilities-unverified")


def remote_model_capabilities(model, provider="openai", supported_parameters=None, base_url=""):
    """Dispatch capability detection for a saved remote profile."""
    kind = str(provider or "openai").strip().casefold()
    if kind == "anthropic":
        return anthropic_model_capabilities(model)
    return openai_compatible_model_capabilities(
        model, supported_parameters=supported_parameters, base_url=base_url
    )


def supported_effort_levels(capabilities):
    """Return canonical model-native levels, without inventing missing levels."""
    if not isinstance(capabilities, dict) or not capabilities.get("supports_effort"):
        return ()
    values = capabilities.get("effort_levels") or ()
    allowed = {str(value).strip().casefold() for value in values}
    return tuple(value for value in EFFORT_ORDER if value in allowed)


def effort_label(value):
    normalized = str(value or "").strip().casefold()
    return EFFORT_LABELS.get(normalized, normalized.title() or "Default")
