"""Model capability detection shared by desktop UI and provider adapters.

Only explicitly advertised or documented model capabilities are enabled. Unknown
remote model IDs remain conservative instead of receiving speculative parameters.
"""
from __future__ import annotations

import re

EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_LABELS = {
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
            can_disable_thinking=True, summary_channel=False):
    levels = tuple(value for value in EFFORT_ORDER if value in set(effort_levels))
    return {
        "supports_thinking": bool(supports_thinking),
        "effort_levels": levels,
        "supports_effort": bool(levels),
        "can_disable_thinking": bool(can_disable_thinking),
        "summary_channel": bool(summary_channel),
        "source": str(source),
    }


def ollama_model_capabilities(info):
    """Parse Ollama /api/show thinking.values and capabilities metadata."""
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
        # A string such as "false" is not a reasoning capability.
        supports = bool(levels or advertised_true)
        can_disable = any(value is False for value in values) or True
        return _result(
            supports_thinking=supports,
            effort_levels=levels,
            source="ollama:/api/show",
            can_disable_thinking=can_disable,
            summary_channel=supports,
        )

    capabilities = _field(info, "capabilities", []) or []
    supports = any(str(value).strip().casefold() == "thinking" for value in capabilities)
    return _result(
        supports_thinking=supports,
        source="ollama:/api/show",
        summary_channel=supports,
    )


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
        levels = EFFORT_ORDER
    elif name.startswith(("claude-opus-4-6", "claude-sonnet-4-6")):
        # max is documented for 4.6; xhigh is not.
        levels = ("low", "medium", "high", "max")
    else:
        return _result(source="anthropic:model-id")

    return _result(
        supports_thinking=True,
        effort_levels=levels,
        source="anthropic:official-model-matrix",
        can_disable_thinking=not always_on,
        summary_channel=True,
    )

def openai_compatible_model_capabilities(model, supported_parameters=None, base_url=""):
    """Read OpenRouter-style supported_parameters or use narrow known model IDs.

    OpenAI-compatible /models endpoints are not required to publish capabilities.
    When metadata is absent, only well-known reasoning model families are
    recognized. Generic/unknown IDs are deliberately not guessed.
    """
    name = str(model or "").strip().casefold()
    params = {
        str(value).strip().casefold()
        for value in (supported_parameters or [])
        if isinstance(value, str) and str(value).strip()
    }
    if "reasoning_effort" in params:
        return _result(
            supports_thinking=True,
            effort_levels=("low", "medium", "high"),
            source="remote:/models.supported_parameters",
            summary_channel=("reasoning" in params or "include_reasoning" in params),
        )
    if "reasoning" in params or "include_reasoning" in params:
        return _result(
            supports_thinking=True,
            source="remote:/models.supported_parameters",
            summary_channel=("reasoning" in params or "include_reasoning" in params),
        )

    # Direct OpenAI reasoning families. These are deliberately conservative
    # common levels; provider/model variants may support additional values.
    short_name = name.split("/")[-1]
    if re.match(r"^(?:o1|o3|o4)(?:-|$)", short_name):
        return _result(
            supports_thinking=True,
            effort_levels=("low", "medium", "high"),
            source="remote:known-openai-reasoning-family",
            summary_channel=False,
        )
    if re.match(r"^gpt-[56](?:[.-]|$)", short_name):
        return _result(
            supports_thinking=True,
            effort_levels=("low", "medium", "high"),
            source="remote:known-openai-reasoning-family",
            summary_channel=False,
        )
    if short_name in {"deepseek-reasoner", "deepseek-r1"}:
        return _result(
            supports_thinking=True,
            source="remote:known-reasoning-model",
            summary_channel=False,
        )
    return _result(source="remote:model-metadata-unavailable")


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
