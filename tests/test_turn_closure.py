import unittest
from agent.core import NovaCore

class TurnClosureTests(unittest.TestCase):
    def test_only_short_acknowledgements_and_stop_phrases_are_closure(self):
        for text in ("thanks", "Thank you!", "stop", "that's all", "مرسی", "فعلا بسه"):
            self.assertTrue(NovaCore._is_task_closure_message(text), text)
        for text in ("thanks, now create a new app", "please update the README", "continue the previous task"):
            self.assertFalse(NovaCore._is_task_closure_message(text), text)

if __name__ == "__main__":
    unittest.main()
