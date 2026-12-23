import unittest

from agent.core import _native_tools_unsupported


class NativeToolsUnsupportedTests(unittest.TestCase):
    def test_detects_unsupported_tool_errors(self):
        self.assertTrue(_native_tools_unsupported(Exception("model does not support tools")))
        self.assertTrue(_native_tools_unsupported(Exception("native tool calling is unsupported")))
        self.assertTrue(_native_tools_unsupported(Exception("this backend does not support tool calls")))

    def test_ignores_unrelated_errors(self):
        self.assertFalse(_native_tools_unsupported(Exception("connection refused")))
        self.assertFalse(_native_tools_unsupported(Exception("rate limit exceeded")))
        self.assertFalse(_native_tools_unsupported(Exception("tool result was empty")))


if __name__ == "__main__":
    unittest.main()
