import unittest

from agent.intent_policy import (
    requires_clarification_before_action,
    should_use_tools,
)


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

    def test_conversation_does_not_enter_tool_loop(self):
        for message in (
            "Hi Nova",
            "I am bored",
            "What is Python?",
            "Give me three small AI project ideas",
            "How does a transformer work?",
        ):
            with self.subTest(message=message):
                self.assertFalse(should_use_tools(message))

    def test_vague_build_interest_does_not_enter_tool_loop(self):
        self.assertFalse(should_use_tools(
            "ok, i am bored and i want to build something small"
        ))
        self.assertFalse(should_use_tools("Maybe we could make something fun"))

    def test_concrete_actions_enter_tool_loop(self):
        for message in (
            "Create a file named notes.txt",
            "Let's build a small calculator app",
            "Fix this bug in my project",
            "Run the test suite",
            "I want to build a to-do list",
        ):
            with self.subTest(message=message):
                self.assertTrue(should_use_tools(message))

    def test_fresh_information_requests_enter_tool_loop(self):
        self.assertTrue(should_use_tools("What is the latest Python release?"))
        self.assertTrue(should_use_tools("Search the web for recent Qwen releases"))

    def test_browser_search_synonyms_enter_tool_loop(self):
        for message in (
            "Please Google the latest Qwen coding model",
            "Browse the web for current Ollama support",
            "Find out about recent Qwen releases",
        ):
            with self.subTest(message=message):
                self.assertTrue(should_use_tools(message))
    def test_persian_search_and_desktop_actions_enter_tool_loop(self):
        for message in (
            "توی اینترنت سرچ کن",
            "برنامه را روی دسکتاپ باز کن",
            "فایل پروژه را بررسی کن",
            "این کد را اجرا کن و تست کن",
        ):
            with self.subTest(message=message):
                self.assertTrue(should_use_tools(message))

    def test_persian_vague_build_interest_still_requires_clarification(self):
        message = "حوصلم سر رفته، بیا یه چیز کوچیک بسازیم"
        self.assertTrue(requires_clarification_before_action(message))
        self.assertFalse(should_use_tools(message))

    def test_explanation_questions_stay_conversational_unless_project_resource_is_named(self):
        self.assertFalse(should_use_tools("How do I write a Python function?"))
        self.assertTrue(should_use_tools("What does README.md do?"))


if __name__ == "__main__":
    unittest.main()
