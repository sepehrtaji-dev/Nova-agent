"""Tests for Anthropic Messages API compatibility and native tool-use mapping."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from model.anthropic import AnthropicBrain
from model.provider import backend_kind, build_brain


CAPTURED = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        CAPTURED.append((self.path, self.headers, payload))
        body = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [
                {"type": "text", "text": "I will inspect the file."},
                {"type": "tool_use", "id": "toolu_1", "name": "read_file",
                 "input": {"path": "README.md"}},
            ],
            "stop_reason": "tool_use",
        }
        raw = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class AnthropicBrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        CAPTURED.clear()
        self.brain = AnthropicBrain(
            model="claude-test", api_key="test-secret-key", base_url=self.base
        )

    def test_messages_api_headers_and_endpoint(self):
        result = self.brain.generate("Hello", system_prompt="Be concise.")
        self.assertEqual(result, "I will inspect the file.")
        path, headers, payload = CAPTURED[-1]
        self.assertEqual(path, "/v1/messages")
        self.assertEqual(headers.get("x-api-key"), "test-secret-key")
        self.assertEqual(headers.get("anthropic-version"), "2023-06-01")
        self.assertEqual(payload["system"], "Be concise.")
        self.assertEqual(payload["model"], "claude-test")

    def test_native_tool_use_is_normalized_for_nova_loop(self):
        result = self.brain.generate_tool_turn(
            [{"role": "user", "content": "Read README."}],
            [{"type": "function", "function": {
                "name": "read_file", "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            }}],
            system_prompt="You are Nova.",
        )
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(result["tool_calls"][0]["function"]["arguments"]), {"path": "README.md"})
        self.assertEqual(CAPTURED[-1][2]["tools"][0]["name"], "read_file")

    def test_openai_tool_history_converts_to_anthropic_blocks(self):
        messages = [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"README.md\"}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "file text"},
        ]
        converted = self.brain._convert_messages(messages)
        self.assertEqual(converted[0]["content"][0]["type"], "tool_use")
        self.assertEqual(converted[1]["content"][0]["type"], "tool_result")
        self.assertEqual(converted[1]["content"][0]["tool_use_id"], "call_1")

    def test_provider_history_omits_unmatched_tool_use_blocks(self):
        retained_calls = [
            {
                "id": f"toolu_{index}",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json.dumps({"path": f"file-{index}.txt"}),
                },
            }
            for index in range(6)
        ]
        provider_content = [
            {"type": "text", "text": "Inspecting files."},
            *[
                {
                    "type": "tool_use",
                    "id": f"toolu_{index}",
                    "name": "read_file",
                    "input": {"path": f"file-{index}.txt"},
                }
                for index in range(7)
            ],
        ]
        messages = [
            {
                "role": "assistant",
                "content": "Inspecting files.",
                "tool_calls": retained_calls,
                "provider_content": provider_content,
            },
            *[
                {
                    "role": "tool",
                    "tool_call_id": f"toolu_{index}",
                    "name": "read_file",
                    "content": "ok",
                }
                for index in range(6)
            ],
        ]

        converted = self.brain._convert_messages(messages)

        replayed_use_ids = [
            block["id"] for block in converted[0]["content"]
            if block.get("type") == "tool_use"
        ]
        result_ids = [
            block["tool_use_id"] for block in converted[1]["content"]
            if block.get("type") == "tool_result"
        ]
        self.assertEqual(replayed_use_ids, [f"toolu_{index}" for index in range(6)])
        self.assertEqual(result_ids, replayed_use_ids)

    def test_provider_factory_selects_anthropic_backend(self):
        env = {
            "NOVA_PROVIDER": "remote",
            "NOVA_API_PROVIDER": "anthropic",
            "NOVA_API_MODEL": "claude-test",
            "NOVA_API_KEY": "test-secret-key",
            "NOVA_API_BASE_URL": self.base,
        }
        with mock.patch.dict(os.environ, env, clear=True):
            brain = build_brain()
            self.assertIsInstance(brain, AnthropicBrain)
            self.assertEqual(backend_kind(brain), "remote")


    def test_streamed_tool_turn_reconstructs_text_and_native_tool_use(self):
        class FakeResponse:
            def __init__(self):
                events = [
                    {"type": "content_block_start", "index": 0,
                     "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "Inspecting."}},
                    {"type": "content_block_start", "index": 1,
                     "content_block": {"type": "tool_use", "id": "toolu_stream",
                                      "name": "read_file", "input": {}}},
                    {"type": "content_block_delta", "index": 1,
                     "delta": {"type": "input_json_delta",
                               "partial_json": '{"path":"README.md"}'}},
                    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
                ]
                self.lines = iter([
                    ("data: " + json.dumps(event) + "\\n").encode()
                    for event in events
                ])
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def readline(self):
                return next(self.lines, b"")

        tokens = []
        with mock.patch("model.anthropic.urllib.request.urlopen",
                        return_value=FakeResponse()) as urlopen:
            result = self.brain.generate_tool_turn_stream(
                messages=[{"role": "user", "content": "Read README."}],
                tools=[{"type": "function", "function": {
                    "name": "read_file", "parameters": {"type": "object"}
                }}],
                on_token=tokens.append,
            )
        self.assertTrue(urlopen.call_args.kwargs["timeout"] >= 1)
        self.assertEqual(tokens, ["Inspecting."])
        self.assertEqual(result["content"], "Inspecting.")
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["tool_calls"][0]["id"], "toolu_stream")
        self.assertEqual(
            json.loads(result["tool_calls"][0]["function"]["arguments"]),
            {"path": "README.md"},
        )
        self.assertEqual(result["provider_content"][1]["input"], {"path": "README.md"})

if __name__ == "__main__":
    unittest.main()
