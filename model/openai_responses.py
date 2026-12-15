"""OpenAI Responses API adapter for reasoning models that require it for tools.

The adapter intentionally shares the OpenAI-compatible settings and model
interface, but uses the Responses API wire format for native function calls.
"""
from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request

from model.remote import (
    OpenAICompatibleBrain,
    RemoteBrainError,
    _DEFAULT_SYSTEM_PROMPT,
    _rate_limit_hint,
    _scrub,
    _iter_stream_lines,
)


def requires_responses_tool_calling(model: str) -> bool:
    """Return true for OpenAI model families documented as Responses-only for tools."""
    name = str(model or "").strip().casefold().split("/")[-1]
    required = (
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6.1-sol",
    )
    return any(name == prefix or name.startswith(prefix + "-") for prefix in required)


class OpenAIResponsesBrain(OpenAICompatibleBrain):
    """OpenAI Responses API adapter with Nova's normalized tool-call contract."""

    def _responses_input(self, messages):
        result = []
        for item in messages or []:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).casefold()
            if role == "tool":
                result.append({
                    "type": "function_call_output",
                    "call_id": str(item.get("tool_call_id", "")),
                    "output": str(item.get("content", "") or ""),
                })
                continue
            if role == "assistant" and isinstance(item.get("tool_calls"), list):
                provider_content = item.get("provider_content")
                if isinstance(provider_content, list) and provider_content:
                    retained_ids = {
                        str(call.get("id", ""))
                        for call in item["tool_calls"]
                        if isinstance(call, dict)
                    }
                    # Stateless Responses conversations must replay the
                    # provider's reasoning items as well as function calls.
                    for block in provider_content:
                        if not isinstance(block, dict):
                            continue
                        if (
                            block.get("type") == "function_call"
                            and str(block.get("call_id") or block.get("id") or "") not in retained_ids
                        ):
                            continue
                        result.append(block)
                    continue
                text = item.get("content")
                if isinstance(text, str) and text:
                    result.append({"role": "assistant", "content": text})
                for call in item["tool_calls"]:
                    if not isinstance(call, dict):
                        continue
                    function = call.get("function")
                    if not isinstance(function, dict):
                        continue
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, dict):
                        arguments = json.dumps(arguments, ensure_ascii=False)
                    elif not isinstance(arguments, str):
                        arguments = "{}"
                    result.append({
                        "type": "function_call",
                        "call_id": str(call.get("id", "")),
                        "name": str(function.get("name", "")),
                        "arguments": arguments,
                    })
                continue
            if role in {"user", "assistant"}:
                result.append({"role": role, "content": str(item.get("content") or "")})
        return result

    @staticmethod
    def _responses_tools(tools):
        converted = []
        for item in tools or []:
            if not isinstance(item, dict):
                continue
            function = item.get("function", item)
            if not isinstance(function, dict) or not function.get("name"):
                continue
            converted.append({
                "type": "function",
                "name": str(function["name"]),
                "description": str(function.get("description", "")),
                "parameters": function.get("parameters") or {
                    "type": "object", "properties": {},
                },
            })
        return converted

    @staticmethod
    def _normalize_tool_response(data):
        content_parts = []
        summary_parts = []
        calls = []
        output = data.get("output", []) if isinstance(data, dict) else []
        for item in output if isinstance(output, list) else []:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "reasoning":
                for part in item.get("summary", []) or []:
                    if isinstance(part, dict) and part.get("type") == "summary_text":
                        value = part.get("text")
                        if isinstance(value, str) and value.strip():
                            summary_parts.append(value)
            elif kind == "function_call":
                calls.append({
                    "id": str(item.get("call_id") or item.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name", "")),
                        "arguments": item.get("arguments", "{}"),
                    },
                })
            elif kind == "message":
                for block in item.get("content", []) or []:
                    if isinstance(block, dict) and block.get("type") in {"output_text", "text"}:
                        value = block.get("text")
                        if isinstance(value, str):
                            content_parts.append(value)
        output_text = data.get("output_text")
        content = output_text if isinstance(output_text, str) else "".join(content_parts)
        summary_text = "\\n".join(summary_parts).strip()
        return {
            "content": content,
            # Only the provider's explicit summary channel is user-visible;
            # raw reasoning content is never parsed or forwarded to the panel.
            "thinking": summary_text,
            "reasoning_summary": summary_text,
            "tool_calls": calls,
            "finish_reason": data.get("status"),
            "provider_metadata": {
                "response_id": data.get("id"),
                "usage": data.get("usage", {}),
            },
            # Preserve opaque provider items (especially reasoning items) so
            # the next stateless request can replay the complete response.
            "provider_content": output if isinstance(output, list) else [],
        }

    def _stream_response(self, payload, on_token=None, on_thought_delta=None, cancel_event=None):
        """Read typed Responses SSE events and return the final response object."""
        payload = dict(payload)
        payload["stream"] = True
        request = urllib.request.Request(
            f"{self.base_url}/responses",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "text/event-stream",
                "User-Agent": "NovaAgent/2.4",
            },
        )
        response_data = None
        text_parts = []
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout, context=ssl.create_default_context()
            ) as response:
                for raw_line in _iter_stream_lines(response, cancel_event, self.timeout):
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    encoded = line[5:].strip()
                    if not encoded or encoded == "[DONE]":
                        continue
                    try:
                        event = json.loads(encoded)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("type")
                    if kind == "response.output_text.delta":
                        delta = event.get("delta")
                        if isinstance(delta, str) and delta:
                            text_parts.append(delta)
                            if callable(on_token):
                                on_token(delta)
                    elif kind == "response.reasoning_summary_text.delta":
                        summary_delta = event.get("delta")
                        if isinstance(summary_delta, str) and summary_delta and callable(on_thought_delta):
                            on_thought_delta(summary_delta)
                    elif kind == "response.completed":
                        value = event.get("response")
                        if isinstance(value, dict):
                            response_data = value
                        break
                    elif kind in {"response.failed", "error"}:
                        value = event.get("response") or event.get("error") or {}
                        detail = value.get("error", value) if isinstance(value, dict) else value
                        if isinstance(detail, dict):
                            detail = detail.get("message", "unknown Responses API error")
                        raise RemoteBrainError(
                            "OpenAI Responses stream failed: " + _scrub(str(detail), self.api_key)
                        )
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")[:500]
            except Exception:
                detail = ""
            finally:
                exc.close()
            detail = _scrub(detail, self.api_key)
            self.last_error = f"HTTP {exc.code}: {detail}"
            hint = _rate_limit_hint(detail) if exc.code == 429 else "Check provider status and request configuration."
            raise RemoteBrainError(
                f"OpenAI Responses stream returned HTTP {exc.code}. {hint}",
                transient=exc.code in (408, 409, 429, 500, 502, 503, 504),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.last_error = _scrub(str(exc), self.api_key)
            raise RemoteBrainError(
                f"OpenAI Responses stream failed: {self.last_error}", transient=True
            ) from exc
        if response_data is None:
            raise RemoteBrainError("OpenAI Responses stream ended without a completed response.")
        if text_parts and not response_data.get("output_text"):
            response_data["output_text"] = "".join(text_parts)
        return response_data

    def generate_tool_turn(self, messages, tools, system_prompt=None, options=None):
        if not self.is_configured():
            raise RemoteBrainError(
                "Remote provider is not fully configured. " + self.configuration_help()
            )
        options = options if isinstance(options, dict) else {}
        payload = {
            "model": self.model,
            "instructions": str(system_prompt or _DEFAULT_SYSTEM_PROMPT),
            "input": self._responses_input(messages),
            "tools": self._responses_tools(tools),
            "tool_choice": "auto",
            "max_output_tokens": int(options.get("max_tokens", 4096)),
            # Do not persist Responses objects by default; Nova owns its own
            # conversation transcript and only needs the returned items.
            "store": False,
        }
        effort = options.get("reasoning_effort") or options.get("effort")
        if effort:
            payload["reasoning"] = {"effort": str(effort)}
        if options.get("show_reasoning"):
            payload.setdefault("reasoning", {})["summary"] = "auto"
        request = urllib.request.Request(
            f"{self.base_url}/responses",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "User-Agent": "NovaAgent/2.4",
            },
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout, context=ssl.create_default_context()
            ) as response:
                data = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")[:500]
            except Exception:
                detail = ""
            finally:
                exc.close()
            detail = _scrub(detail, self.api_key)
            self.last_error = f"HTTP {exc.code}: {detail}"
            hint = _rate_limit_hint(detail) if exc.code == 429 else "Check provider status and request configuration."
            raise RemoteBrainError(
                f"OpenAI Responses request returned HTTP {exc.code}. {hint}",
                transient=exc.code in (408, 409, 429, 500, 502, 503, 504),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.last_error = _scrub(str(exc), self.api_key)
            raise RemoteBrainError(
                f"OpenAI Responses request failed: {self.last_error}", transient=True
            ) from exc
        except json.JSONDecodeError as exc:
            raise RemoteBrainError("OpenAI Responses API returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise RemoteBrainError("OpenAI Responses API returned an unexpected response.")
        if isinstance(data.get("error"), (dict, str)):
            error = data["error"]
            detail = error.get("message", "unknown error") if isinstance(error, dict) else error
            raise RemoteBrainError("OpenAI Responses error: " + _scrub(str(detail), self.api_key))

        return self._normalize_tool_response(data)

    def generate(self, prompt, system_prompt=None, json_mode=False, options=None):
        """Generate ordinary text through Responses too, not Chat Completions."""
        if not self.is_configured():
            raise RemoteBrainError(
                "Remote provider is not fully configured. " + self.configuration_help()
            )
        options = options if isinstance(options, dict) else {}
        payload = {
            "model": self.model,
            "instructions": str(system_prompt or _DEFAULT_SYSTEM_PROMPT),
            "input": str(prompt or ""),
            "max_output_tokens": int(options.get("max_tokens", options.get("num_predict", 4096))),
            "store": False,
        }
        effort = options.get("reasoning_effort") or options.get("effort")
        if effort:
            payload["reasoning"] = {"effort": str(effort)}
        if options.get("show_reasoning"):
            payload.setdefault("reasoning", {})["summary"] = "auto"
        if json_mode:
            payload["text"] = {"format": {"type": "json_object"}}
        request = urllib.request.Request(
            f"{self.base_url}/responses",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "User-Agent": "NovaAgent/2.4",
            },
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout, context=ssl.create_default_context()
            ) as response:
                data = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")[:500]
            except Exception:
                detail = ""
            finally:
                exc.close()
            detail = _scrub(detail, self.api_key)
            self.last_error = f"HTTP {exc.code}: {detail}"
            hint = _rate_limit_hint(detail) if exc.code == 429 else "Check provider status and request configuration."
            raise RemoteBrainError(
                f"OpenAI Responses request returned HTTP {exc.code}. {hint}",
                transient=exc.code in (408, 409, 429, 500, 502, 503, 504),
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.last_error = _scrub(str(exc), self.api_key)
            raise RemoteBrainError(
                f"OpenAI Responses request failed: {self.last_error}", transient=True
            ) from exc
        except json.JSONDecodeError as exc:
            raise RemoteBrainError("OpenAI Responses API returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise RemoteBrainError("OpenAI Responses API returned an unexpected response.")
        if isinstance(data.get("error"), (dict, str)):
            error = data["error"]
            detail = error.get("message", "unknown error") if isinstance(error, dict) else error
            raise RemoteBrainError("OpenAI Responses error: " + _scrub(str(detail), self.api_key))
        output_text = data.get("output_text")
        if isinstance(output_text, str):
            return output_text.strip()
        parts = []
        for item in data.get("output", []) if isinstance(data.get("output"), list) else []:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for block in item.get("content", []) or []:
                if isinstance(block, dict) and block.get("type") in {"output_text", "text"}:
                    value = block.get("text")
                    if isinstance(value, str):
                        parts.append(value)
        return "".join(parts).strip()

    def generate_stream(
        self, prompt, on_token, system_prompt=None, json_mode=False, options=None,
        on_thought_delta=None, cancel_event=None,
    ):
        """Stream Responses text deltas while honoring cooperative cancellation."""
        if not self.is_configured():
            raise RemoteBrainError(
                "Remote provider is not fully configured. " + self.configuration_help()
            )
        options = options if isinstance(options, dict) else {}
        payload = {
            "model": self.model,
            "instructions": str(system_prompt or _DEFAULT_SYSTEM_PROMPT),
            "input": str(prompt or ""),
            "max_output_tokens": int(options.get("max_tokens", options.get("num_predict", 4096))),
            "store": False,
        }
        effort = options.get("reasoning_effort") or options.get("effort")
        if effort:
            payload["reasoning"] = {"effort": str(effort)}
        if options.get("show_reasoning"):
            payload.setdefault("reasoning", {})["summary"] = "auto"
        if json_mode:
            payload["text"] = {"format": {"type": "json_object"}}
        response = self._stream_response(
            payload,
            on_token=on_token,
            on_thought_delta=on_thought_delta if options.get("show_reasoning") else None,
            cancel_event=cancel_event,
        )
        return str(response.get("output_text") or "").strip()

    def generate_tool_turn_stream(
        self, messages, tools, system_prompt=None, options=None,
        on_token=None, on_thought_delta=None, cancel_event=None,
    ):
        """Stream text while preserving native function calls and reasoning items."""
        if not self.is_configured():
            raise RemoteBrainError(
                "Remote provider is not fully configured. " + self.configuration_help()
            )
        options = options if isinstance(options, dict) else {}
        payload = {
            "model": self.model,
            "instructions": str(system_prompt or _DEFAULT_SYSTEM_PROMPT),
            "input": self._responses_input(messages),
            "tools": self._responses_tools(tools),
            "tool_choice": "auto",
            "max_output_tokens": int(options.get("max_tokens", 4096)),
            "store": False,
        }
        effort = options.get("reasoning_effort") or options.get("effort")
        if effort:
            payload["reasoning"] = {"effort": str(effort)}
        if options.get("show_reasoning"):
            payload.setdefault("reasoning", {})["summary"] = "auto"
        response = self._stream_response(
            payload,
            on_token=on_token,
            on_thought_delta=on_thought_delta if options.get("show_reasoning") else None,
            cancel_event=cancel_event,
        )
        return self._normalize_tool_response(response)
