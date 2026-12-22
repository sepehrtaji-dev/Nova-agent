import json
import unittest
from unittest import mock

from model.openai_responses import (
    OpenAIResponsesBrain,
    requires_responses_tool_calling,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class FakeStreamResponse:
    def __init__(self, events):
        self.lines = iter(
            [(b"data: " + json.dumps(event).encode("utf-8") + b"\n") for event in events]
            + [b"data: [DONE]\n"]
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def readline(self):
        return next(self.lines, b"")

    def close(self):
        return None


class OpenAIResponsesBrainTests(unittest.TestCase):
    def setUp(self):
        self.brain = OpenAIResponsesBrain(
            model="gpt-6.3-astra",
            api_key="test-key",
            base_url="https://api.openai.com/v1",
        )

    def test_detects_models_that_require_responses_for_tool_calls(self):
        for model in (
            "gpt-6.3-astra",
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6.1-terra",
            "gpt-6.1-sol",
        ):
            with self.subTest(model=model):
                self.assertTrue(requires_responses_tool_calling(model))
        self.assertFalse(requires_responses_tool_calling("gpt-5.6"))
        self.assertFalse(requires_responses_tool_calling("qwen-local"))

    def test_converts_native_tool_history_to_responses_items(self):
        messages = [
            {"role": "user", "content": "Search for Nova."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-search",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "Nova agent"},
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call-search",
                "name": "web_search",
                "content": "{\"ok\": true}",
            },
        ]
        self.assertEqual(self.brain._responses_input(messages), [
            {"role": "user", "content": "Search for Nova."},
            {
                "type": "function_call",
                "call_id": "call-search",
                "name": "web_search",
                "arguments": "{\"query\": \"Nova agent\"}",
            },
            {
                "type": "function_call_output",
                "call_id": "call-search",
                "output": "{\"ok\": true}",
            },
        ])

    def test_replays_provider_reasoning_items_with_matching_function_calls(self):
        messages = [{
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call-keep",
                "function": {"name": "web_search", "arguments": {"query": "Nova"}},
            }],
            "provider_content": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {
                    "type": "function_call",
                    "call_id": "call-keep",
                    "name": "web_search",
                    "arguments": json.dumps({"query": "Nova"}),
                },
                {
                    "type": "function_call",
                    "call_id": "call-drop",
                    "name": "delete_file",
                    "arguments": "{}",
                },
            ],
        }]
        replayed = self.brain._responses_input(messages)
        self.assertEqual([item["type"] for item in replayed], ["reasoning", "function_call"])
        self.assertEqual(replayed[0]["id"], "rs_1")
        self.assertEqual(replayed[1]["call_id"], "call-keep")

    def test_sends_responses_payload_and_normalizes_function_call(self):
        response = {
            "id": "resp_123",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "web_search",
                    "arguments": "{\"query\":\"Nova\"}",
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 4},
        }
        with mock.patch(
            "model.openai_responses.urllib.request.urlopen",
            return_value=FakeResponse(response),
        ) as urlopen:
            result = self.brain.generate_tool_turn(
                messages=[{"role": "user", "content": "Search Nova."}],
                tools=[{
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "Search the web",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                        },
                    },
                }],
                system_prompt="Nova system",
                options={"reasoning_effort": "high", "temperature": 0.1, "show_reasoning": True},
            )

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertTrue(request.full_url.endswith("/responses"))
        self.assertEqual(payload["instructions"], "Nova system")
        self.assertEqual(payload["reasoning"], {"effort": "high", "summary": "auto"})
        self.assertNotIn("temperature", payload)
        self.assertFalse(payload["store"])
        self.assertEqual(payload["tools"][0]["name"], "web_search")
        self.assertEqual(result["tool_calls"][0]["id"], "call_1")
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "web_search")
        self.assertEqual(
            json.loads(result["tool_calls"][0]["function"]["arguments"]),
            {"query": "Nova"},
        )

    def test_plain_generation_uses_responses_api_and_model_reasoning_effort(self):
        response = {
            "status": "completed",
            "output_text": "Ordinary answer.",
            "output": [],
        }
        with mock.patch(
            "model.openai_responses.urllib.request.urlopen",
            return_value=FakeResponse(response),
        ) as urlopen:
            answer = self.brain.generate(
                "Say hello.",
                system_prompt="Nova system",
                options={"reasoning_effort": "high", "temperature": 0.1},
            )
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertTrue(request.full_url.endswith("/responses"))
        self.assertEqual(answer, "Ordinary answer.")
        self.assertEqual(payload["reasoning"], {"effort": "high"})
        self.assertNotIn("temperature", payload)
        self.assertFalse(payload["store"])

    def test_streams_responses_text_and_returns_native_tool_calls(self):
        response = {
            "id": "resp_stream",
            "status": "completed",
            "output_text": "Searching now.",
            "output": [{
                "type": "function_call",
                "id": "fc_stream",
                "call_id": "call_stream",
                "name": "web_search",
                "arguments": json.dumps({"query": "Nova agent"}),
            }],
        }
        events = [
            {"type": "response.reasoning_summary_text.delta", "delta": "Checking the search request."},
            {"type": "response.output_text.delta", "delta": "Searching "},
            {"type": "response.output_text.delta", "delta": "now."},
            {"type": "response.completed", "response": response},
        ]
        streamed = []
        summaries = []
        with mock.patch(
            "model.openai_responses.urllib.request.urlopen",
            return_value=FakeStreamResponse(events),
        ) as urlopen:
            result = self.brain.generate_tool_turn_stream(
                messages=[{"role": "user", "content": "Search Nova."}],
                tools=[],
                options={"reasoning_effort": "high", "show_reasoning": True},
                on_token=streamed.append,
                on_thought_delta=summaries.append,
            )
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertTrue(payload["stream"])
        self.assertEqual(streamed, ["Searching ", "now."])
        self.assertEqual(summaries, ["Checking the search request."])
        self.assertEqual(payload["reasoning"], {"effort": "high", "summary": "auto"})
        self.assertEqual(result["content"], "Searching now.")
        self.assertEqual(result["tool_calls"][0]["id"], "call_stream")

    def test_normalizer_exposes_only_provider_reasoning_summary(self):
        result = OpenAIResponsesBrain._normalize_tool_response({
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{
                        "type": "summary_text",
                        "text": "Validated the tool result against the request.",
                    }],
                    "content": [{
                        "type": "reasoning_text",
                        "text": "PRIVATE INTERNAL REASONING MUST NOT BE SHOWN",
                    }],
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Done."}],
                },
            ],
        })
        self.assertEqual(
            result["thinking"], "Validated the tool result against the request."
        )
        self.assertNotIn("PRIVATE INTERNAL REASONING", result["thinking"])
        self.assertEqual(result["content"], "Done.")

    def test_extracts_final_text_from_responses_message_items(self):
        response = {
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "Research complete."}],
            }],
        }
        with mock.patch(
            "model.openai_responses.urllib.request.urlopen",
            return_value=FakeResponse(response),
        ):
            result = self.brain.generate_tool_turn(
                messages=[{"role": "user", "content": "Summarize."}],
                tools=[],
            )
        self.assertEqual(result["content"], "Research complete.")
        self.assertEqual(result["tool_calls"], [])


class ResponsesOptionTests(unittest.TestCase):
    def test_max_output_tokens_unifies_options_and_tolerates_none(self):
        from model.openai_responses import OpenAIResponsesBrain
        resolve = OpenAIResponsesBrain._max_output_tokens
        self.assertEqual(resolve({}), 4096)
        self.assertEqual(resolve({"max_tokens": None}), 4096)
        self.assertEqual(resolve({"num_predict": 123}), 123)
        self.assertEqual(resolve({"max_tokens": 256, "num_predict": 123}), 256)
        self.assertEqual(resolve({"max_tokens": "not-a-number"}), 4096)

    def test_reasoning_summaries_join_with_real_newlines(self):
        from model.openai_responses import OpenAIResponsesBrain
        data = {"output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "first"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "second"}]},
        ]}
        result = OpenAIResponsesBrain._normalize_tool_response(data)
        self.assertEqual(result["thinking"], "first\nsecond")
        self.assertNotIn("\\n", result["thinking"])


if __name__ == "__main__":
    unittest.main()
