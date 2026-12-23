"""Persisted model-backend settings for the Nova desktop app.

The desktop app lets the user pick a local Ollama model or enter an API key,
base URL, and model for a remote provider. Those choices are stored here so they
survive a restart, and are applied to the environment the rest of Nova already
reads (NOVA_PROVIDER, NOVA_API_*), so no other module needs to change.

The API key is stored in a separate file with restrictive permissions where the
platform supports it. It is never written to logs and never displayed in full.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import tempfile
from pathlib import Path

from model.capabilities import EFFORT_ORDER

SETTINGS_ENV = "NOVA_SETTINGS_FILE"

DEFAULT_SETTINGS = {
    "provider": "local",          # local | remote
    "local_model": "",
    "api_base_url": "https://api.openai.com/v1",
    "api_model": "",
    "api_key": "",
    "api_protocol": "auto",
    "effort": "medium",
    "assistant_font_size": "19",
    "sidebar_collapsed": "false",
    "context_window_tokens": "16384",
    "remote_models": "[]",
    "active_remote_model_id": "",
    "model_instructions": "",
    "profile_name": "",
    "profile_age": "",
    "profile_occupation": "",
    "profile_avatar": "",
}


def settings_path() -> Path:
    configured = os.getenv(SETTINGS_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    home = Path(os.getenv("NOVA_HOME", Path.home() / ".nova"))
    return home / "settings.json"


def _secret_path(path=None) -> Path:
    settings_file = Path(path) if path is not None else settings_path()
    return settings_file.with_name("secrets.dat")


def _protect_secret_bytes(data: bytes) -> bytes:
    """Encrypt secret data with the current Windows user's DPAPI identity."""
    if os.name != "nt":
        return data
    import ctypes
    from ctypes import wintypes

    class DataBlob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

    source = ctypes.create_string_buffer(data)
    source_blob = DataBlob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_byte)))
    output_blob = DataBlob()
    if not ctypes.windll.crypt32.CryptProtectData(
        ctypes.byref(source_blob), "Nova API credentials", None, None, None, 1,
        ctypes.byref(output_blob),
    ):
        raise OSError("Windows DPAPI could not protect Nova API credentials.")
    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(output_blob.pbData)


def _unprotect_secret_bytes(data: bytes) -> bytes:
    """Decrypt DPAPI data for the same Windows user; non-Windows uses mode 0600."""
    if os.name != "nt":
        return data
    import ctypes
    from ctypes import wintypes

    class DataBlob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

    source = ctypes.create_string_buffer(data)
    source_blob = DataBlob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_byte)))
    output_blob = DataBlob()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(source_blob), None, None, None, None, 1, ctypes.byref(output_blob)
    ):
        raise OSError("Windows DPAPI could not unlock Nova API credentials.")
    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(output_blob.pbData)


def _read_secret_store(path=None) -> dict:
    secret_file = _secret_path(path)
    try:
        raw = secret_file.read_bytes()
    except OSError:
        return {"api_key": "", "remote_profiles": {}}
    try:
        value = json.loads(_unprotect_secret_bytes(raw).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("secret store is not a JSON object")
        profiles = value.get("remote_profiles")
        return {
            "api_key": str(value.get("api_key") or ""),
            "remote_profiles": profiles if isinstance(profiles, dict) else {},
        }
    except (ValueError, TypeError, OSError) as exc:
        logging.warning("Could not read the protected secret store %s: %s", secret_file, exc)
        return {"api_key": "", "remote_profiles": {}}


def _write_secret_store(secrets: dict, path=None):
    target = _secret_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(secrets, ensure_ascii=False).encode("utf-8")
    protected = _protect_secret_bytes(raw)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    _restrict(Path(temp_name))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(protected)
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    _restrict(target)


def _write_settings_file(path: Path, values: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    _restrict(Path(temp_name))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(values, handle, indent=2)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    _restrict(path)


def _parse_remote_profiles(raw):
    try:
        profiles = json.loads(raw or "[]")
    except (TypeError, json.JSONDecodeError):
        return []
    return [dict(item) for item in profiles if isinstance(item, dict)] if isinstance(profiles, list) else []


def load_settings() -> dict:
    """Load settings and restore API credentials from the protected secret store."""
    values = dict(DEFAULT_SETTINGS)
    path = settings_path()
    stored = {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            stored = json.load(handle)
        if isinstance(stored, dict):
            for key in DEFAULT_SETTINGS:
                if key not in {"api_key", "remote_models"} and isinstance(stored.get(key), str):
                    values[key] = stored[key]
            if isinstance(stored.get("remote_models"), str):
                values["remote_models"] = stored["remote_models"]
    except (OSError, json.JSONDecodeError):
        stored = {}

    secrets = _read_secret_store(path)
    profiles = _parse_remote_profiles(values.get("remote_models", "[]"))
    legacy_api_key = str(stored.get("api_key") or "") if isinstance(stored, dict) else ""
    legacy_profile_keys = {}
    migrated = bool(legacy_api_key)
    for profile in profiles:
        profile_id = str(profile.get("id") or "").strip()
        profile_key = str(profile.pop("api_key", "") or "")
        if profile_id and profile_key:
            legacy_profile_keys[profile_id] = profile_key
            migrated = True

    if legacy_api_key and not secrets.get("api_key"):
        secrets["api_key"] = legacy_api_key
    if legacy_profile_keys:
        profile_secrets = dict(secrets.get("remote_profiles") or {})
        for profile_id, profile_key in legacy_profile_keys.items():
            profile_secrets.setdefault(profile_id, profile_key)
        secrets["remote_profiles"] = profile_secrets
    if migrated:
        try:
            _write_secret_store(secrets, path)
            sanitized = dict(stored)
            sanitized.pop("api_key", None)
            sanitized["remote_models"] = json.dumps(profiles, ensure_ascii=False)
            _write_settings_file(path, sanitized)
        except OSError:
            # Keep the application usable if the settings directory becomes
            # read-only; the legacy plaintext file remains untouched.
            pass

    values["api_key"] = str(secrets.get("api_key") or "")
    profile_secrets = secrets.get("remote_profiles") or {}
    for profile in profiles:
        profile_id = str(profile.get("id") or "").strip()
        profile["api_key"] = str(profile_secrets.get(profile_id) or "")
    values["remote_models"] = json.dumps(profiles, ensure_ascii=False)

    if values.get("assistant_font_size") in {"16", "18"}:
        values["assistant_font_size"] = "19"
    return values


def save_settings(settings: dict) -> tuple[bool, str]:
    """Persist settings separately from protected API credentials."""
    if not isinstance(settings, dict):
        return False, "settings must be a mapping"

    merged = dict(DEFAULT_SETTINGS)
    for key in DEFAULT_SETTINGS:
        value = settings.get(key, merged[key])
        merged[key] = str(value) if value is not None else ""

    path = settings_path()
    try:
        profiles = _parse_remote_profiles(merged.get("remote_models", "[]"))
        existing = _read_secret_store(path)
        existing_profiles = existing.get("remote_profiles") or {}
        profile_secrets = {}
        for profile in profiles:
            profile_id = str(profile.get("id") or "").strip()
            if not profile_id:
                continue
            profile_key = str(profile.pop("api_key", "") or "")
            if profile_key:
                profile_secrets[profile_id] = profile_key
            elif profile_id in existing_profiles:
                profile_secrets[profile_id] = existing_profiles[profile_id]
        api_key = str(merged.pop("api_key", "") or "") or str(existing.get("api_key") or "")
        secrets = {
            "api_key": api_key,
            "remote_profiles": profile_secrets,
        }
        _write_secret_store(secrets, path)
        merged["remote_models"] = json.dumps(profiles, ensure_ascii=False)
        _write_settings_file(path, merged)
        return True, f"Saved to {path}"
    except (OSError, ValueError, TypeError) as exc:
        return False, f"Could not save settings: {exc}"


def _restrict(path: Path):
    """Best-effort owner-only permissions; a no-op where unsupported."""
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def masked_key(key: str) -> str:
    """Short, non-reversible display form of an API key."""
    key = str(key or "")
    if not key:
        return "(not set)"
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]}"


def apply_to_environment(settings: dict) -> dict:
    """Apply the selected local or saved remote profile to Nova's runtime."""
    if not isinstance(settings, dict):
        return {}
    provider = str(settings.get("provider", "local")).strip().lower()
    if provider not in {"local", "remote"}:
        provider = "local"
    applied = {"NOVA_PROVIDER": provider}
    effort = str(settings.get("effort", "medium")).strip().lower()
    if effort not in set(EFFORT_ORDER) | {"off", "novacode"}:
        effort = "medium"
    applied["NOVA_EFFORT"] = effort
    try:
        context_tokens = int(settings.get("context_window_tokens", "16384"))
    except (TypeError, ValueError):
        context_tokens = 16384
    context_tokens = min(131072, max(4096, context_tokens))
    applied["NOVA_NUM_CTX"] = str(context_tokens)
    applied["NOVA_TOOL_NUM_CTX"] = str(context_tokens)
    try:
        profiles = json.loads(settings.get("remote_models", "[]") or "[]")
        if not isinstance(profiles, list):
            profiles = []
    except (TypeError, json.JSONDecodeError):
        profiles = []
    selected_id = str(settings.get("active_remote_model_id", "") or "")
    profile = next((item for item in profiles if isinstance(item, dict)
                    and str(item.get("id", "")) == selected_id), None)
    if provider == "remote":
        api_provider = str((profile or {}).get("provider", "openai")).strip().lower()
        if api_provider not in {"openai", "anthropic"}:
            api_provider = "openai"
        values = {
            "NOVA_API_PROVIDER": api_provider,
            "NOVA_API_MODEL": str((profile or {}).get("model") or settings.get("api_model", "")).strip(),
            "NOVA_API_BASE_URL": str((profile or {}).get("base_url") or settings.get("api_base_url", "")).strip(),
            "NOVA_API_KEY": str((profile or {}).get("api_key") or settings.get("api_key", "")).strip(),
            "NOVA_API_PROTOCOL": str(
                (profile or {}).get("protocol") or settings.get("api_protocol", "auto")
            ).strip().lower(),
        }
        if values["NOVA_API_PROTOCOL"] not in {"auto", "responses", "chat_completions"}:
            values["NOVA_API_PROTOCOL"] = "auto"
        applied.update({key: value for key, value in values.items() if value})
    local_model = str(settings.get("local_model", "")).strip()
    if provider == "local" and local_model:
        applied["NOVA_MODEL"] = local_model
    for name in (
        "NOVA_API_KEY", "NOVA_API_MODEL", "NOVA_API_BASE_URL",
        "NOVA_API_PROVIDER", "NOVA_API_PROTOCOL",
    ):
        os.environ.pop(name, None)
    for name, value in applied.items():
        os.environ[name] = value
    if provider == "local":
        for name in (
            "NOVA_API_KEY", "NOVA_API_MODEL", "NOVA_API_BASE_URL",
            "NOVA_API_PROVIDER", "NOVA_API_PROTOCOL",
        ):
            os.environ.pop(name, None)
    os.environ["NOVA_MODEL_INSTRUCTIONS"] = str(settings.get("model_instructions", "") or "")
    profile_lines = []
    for key, label in (("profile_name", "User name"), ("profile_age", "User age"),
                       ("profile_occupation", "User occupation")):
        value = str(settings.get(key, "") or "").strip()
        if value:
            profile_lines.append(f"{label}: {value}")
    os.environ["NOVA_USER_PROFILE"] = "\n".join(profile_lines)
    return applied


def _selected_remote_profile(settings):
    profiles = _parse_remote_profiles(settings.get("remote_models", "[]"))
    selected_id = str(settings.get("active_remote_model_id", "") or "")
    return next((
        item for item in profiles
        if str(item.get("id", "")) == selected_id
    ), {})


def remote_ready(settings: dict) -> bool:
    profile = _selected_remote_profile(settings)
    model = str(profile.get("model") or settings.get("api_model", "")).strip()
    key = str(profile.get("api_key") or settings.get("api_key", "")).strip()
    return bool(
        str(settings.get("provider", "")).strip().lower() == "remote"
        and model and key
    )


def summarise(settings: dict) -> str:
    """One-line, honest description of the configured backend for display."""
    if remote_ready(settings):
        profile = _selected_remote_profile(settings)
        model = str(profile.get("model") or settings.get("api_model", ""))
        base_url = str(profile.get("base_url") or settings.get("api_base_url", ""))
        host = base_url.split("//")[-1].split("/")[0]
        return (
            f"Remote model '{model}' via {host or 'remote'} "
            "\u2014 prompts and tool results are sent to that provider."
        )
    if str(settings.get("provider", "")).strip().lower() == "remote":
        return "Remote selected but incomplete \u2014 a model and API key are required."
    model = str(settings.get("local_model", "")).strip() or "auto-detected model"
    return f"Local Ollama model '{model}' \u2014 nothing leaves this computer."
