import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config.model_settings import apply_to_environment, load_settings, remote_ready, save_settings


class ModelSettingsSecretTests(unittest.TestCase):
    def test_api_keys_are_not_written_to_plain_settings_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            profiles = [{
                "id": "profile-1",
                "provider": "openai",
                "model": "gpt-6.3-astra",
                "base_url": "https://api.openai.com/v1",
                "api_key": "profile-secret-value",
            }]
            settings = {
                "provider": "remote",
                "api_model": "gpt-6.3-astra",
                "api_key": "primary-secret-value",
                "remote_models": json.dumps(profiles),
                "active_remote_model_id": "profile-1",
            }
            with patch.dict(os.environ, {"NOVA_SETTINGS_FILE": str(path)}):
                ok, _ = save_settings(settings)
                self.assertTrue(ok)
                raw = path.read_text(encoding="utf-8")
                stored = json.loads(raw)
                stored_profiles = json.loads(stored["remote_models"])

                self.assertNotIn("primary-secret-value", raw)
                self.assertNotIn("profile-secret-value", raw)
                self.assertNotIn("api_key", stored)
                self.assertNotIn("api_key", stored_profiles[0])

                restored = load_settings()
                self.assertEqual(restored["api_key"], "primary-secret-value")
                restored_profiles = json.loads(restored["remote_models"])
                self.assertEqual(
                    restored_profiles[0]["api_key"], "profile-secret-value"
                )

    def test_api_protocol_is_scoped_to_the_active_remote_profile(self):
        remote = {
            "provider": "remote",
            "active_remote_model_id": "responses-profile",
            "remote_models": json.dumps([{
                "id": "responses-profile",
                "provider": "openai",
                "model": "gpt-6.3-astra",
                "base_url": "https://api.openai.com/v1",
                "api_key": "profile-secret",
                "protocol": "responses",
            }]),
        }
        with patch.dict(os.environ, {"NOVA_API_PROTOCOL": "chat_completions"}, clear=True):
            apply_to_environment(remote)
            self.assertEqual(os.environ["NOVA_API_PROTOCOL"], "responses")
            apply_to_environment({"provider": "local", "local_model": "qwen2.5-coder:14b"})
            self.assertNotIn("NOVA_API_PROTOCOL", os.environ)

    def test_remote_ready_uses_the_selected_saved_profile_credentials(self):
        settings = {
            "provider": "remote",
            "api_model": "",
            "api_key": "",
            "active_remote_model_id": "profile-1",
            "remote_models": json.dumps([{
                "id": "profile-1",
                "model": "claude-sonnet-5-5",
                "api_key": "profile-secret",
            }]),
        }
        self.assertTrue(remote_ready(settings))

    def test_legacy_plaintext_keys_are_migrated_out_of_settings_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            legacy = {
                "provider": "remote",
                "api_key": "legacy-primary-secret",
                "remote_models": json.dumps([{
                    "id": "legacy-profile",
                    "provider": "anthropic",
                    "model": "claude-sonnet-5-5",
                    "api_key": "legacy-profile-secret",
                }]),
            }
            path.write_text(json.dumps(legacy), encoding="utf-8")

            with patch.dict(os.environ, {"NOVA_SETTINGS_FILE": str(path)}):
                restored = load_settings()
                sanitized = path.read_text(encoding="utf-8")
                stored = json.loads(sanitized)
                profiles = json.loads(stored["remote_models"])

                self.assertEqual(restored["api_key"], "legacy-primary-secret")
                self.assertEqual(profiles[0].get("api_key"), None)
                self.assertNotIn("legacy-primary-secret", sanitized)
                self.assertNotIn("legacy-profile-secret", sanitized)
                self.assertEqual(
                    json.loads(restored["remote_models"])[0]["api_key"],
                    "legacy-profile-secret",
                )
                self.assertTrue((Path(directory) / "secrets.dat").exists())


class SecretMergeTests(unittest.TestCase):
    def test_partial_save_preserves_existing_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            with patch.dict(os.environ, {"NOVA_SETTINGS_FILE": str(path)}):
                ok, _ = save_settings({"provider": "remote", "api_key": "keep-me"})
                self.assertTrue(ok)
                ok, _ = save_settings({"provider": "local"})
                self.assertTrue(ok)
                restored = load_settings()
                self.assertEqual(restored["api_key"], "keep-me")

    def test_partial_save_preserves_existing_profile_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            profiles = [{"id": "p1", "model": "m", "api_key": "profile-key"}]
            with patch.dict(os.environ, {"NOVA_SETTINGS_FILE": str(path)}):
                ok, _ = save_settings({"remote_models": json.dumps(profiles)})
                self.assertTrue(ok)
                ok, _ = save_settings(
                    {"remote_models": json.dumps([{"id": "p1", "model": "m"}])}
                )
                self.assertTrue(ok)
                restored = load_settings()
                restored_profiles = json.loads(restored["remote_models"])
                self.assertEqual(restored_profiles[0]["api_key"], "profile-key")


class EffortPassthroughTests(unittest.TestCase):
    def test_native_effort_levels_survive_apply_to_environment(self):
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "off"):
            with patch.dict(os.environ, {}, clear=False):
                applied = apply_to_environment({"provider": "local", "effort": effort})
                self.assertEqual(applied["NOVA_EFFORT"], effort, effort)

    def test_unknown_effort_falls_back_to_medium(self):
        with patch.dict(os.environ, {}, clear=False):
            applied = apply_to_environment({"provider": "local", "effort": "ludicrous"})
            self.assertEqual(applied["NOVA_EFFORT"], "medium")


if __name__ == "__main__":
    unittest.main()
