import unittest

from agent.intent_policy import requires_clarification_before_action


class IntentPolicyTests(unittest.TestCase):
    def test_boredom_and_vague_build_wish_require_clarification(self):
        self.assertTrue(requires_clarification_before_action(
            "ok, i am bored and i want to build something small"
        ))

    def test_vague_project_wish_does_not_authorize_creation(self):
        self.assertTrue(requires_clarification_before_action("I want to build a small project"))
        self.assertTrue(requires_clarification_before_action("Maybe we could make something fun"))

    def test_concrete_project_target_remains_actionable(self):
        self.assertFalse(requires_clarification_before_action("I want to build a to-do list"))
        self.assertFalse(requires_clarification_before_action("Let's build a small calculator"))

    def test_explicit_imperative_is_not_blocked(self):
        self.assertFalse(requires_clarification_before_action("Create a file named notes.txt"))
        self.assertFalse(requires_clarification_before_action("Search for recent Python releases"))

    def test_ordinary_conversation_is_not_blocked(self):
        self.assertFalse(requires_clarification_before_action("I am bored"))
        self.assertFalse(requires_clarification_before_action("What should I build?"))


if __name__ == "__main__":
    unittest.main()
