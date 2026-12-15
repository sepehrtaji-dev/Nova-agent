import unittest

from agent.tool_loop import ToolCallingLoop


class UnverifiedToolResultTests(unittest.TestCase):
    def make_loop(self):
        return ToolCallingLoop(
            brain=object(),
            tools=object(),
            verifier=None,
            allowed_tools=[],
            status=None,
        )

    def test_unverified_side_effect_cannot_mark_run_completed(self):
        loop = self.make_loop()
        loop._unverified_calls = [{
            "tool": "desktop",
            "message": "No independent verifier is registered.",
        }]

        answer = loop._store_run_state("Open VS Code", "VS Code was opened.")

        self.assertFalse(loop.last_run_state["completed"])
        self.assertEqual(loop.last_run_state["status"], "needs_attention")
        self.assertEqual(loop.last_run_state["unverified_tools"], ["desktop"])
        self.assertIn("could not independently verify", answer)
        self.assertIn("unconfirmed", answer)

    def test_unverified_results_are_sent_back_for_independent_verification(self):
        loop = self.make_loop()
        loop._unverified_calls = [
            {"tool": "terminal", "message": "No verifier."},
            {"tool": "desktop", "message": "No verifier."},
        ]

        unfinished = loop._unfinished_work([])

        self.assertIn("terminal", unfinished)
        self.assertIn("desktop", unfinished)
        self.assertIn("independent read/check", unfinished)

    def test_verified_run_can_still_complete(self):
        loop = self.make_loop()
        answer = loop._store_run_state("Read a file", "The file was read and verified.")

        self.assertTrue(loop.last_run_state["completed"])
        self.assertEqual(loop.last_run_state["status"], "completed")
        self.assertNotIn("Verification note:", answer)


if __name__ == "__main__":
    unittest.main()
