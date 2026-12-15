import unittest
from types import SimpleNamespace

from agent.tool_awareness import select_tools_for_request


class RequestScopedToolTests(unittest.TestCase):
    def setUp(self):
        names = {
            "web_search": "web",
            "web_fetch": "web",
            "read_file": "pc",
            "find_files": "pc",
            "list_files": "pc",
            "write_file": "pc",
            "edit_file": "pc",
            "terminal": "pc",
            "update_plan": "pc",
            "spawn_subagent": "pc",
            "desktop": "pc",
            "git": "git",
            "github": "git",
            "get_me": "git",
            "noviqx_github_get_repository": "git",
            "noviqx_github_list_issues": "git",
            "noviqx_github_create_issue": "git",
            "noviqx_github_merge_pull_request": "git",
        }
        self.core = SimpleNamespace(tools=SimpleNamespace(tools={
            name: {"capability": capability} for name, capability in names.items()
        }))
        self.allowed = set(names)

    def select(self, message):
        return select_tools_for_request(self.core, message, self.allowed)

    def test_chat_does_not_receive_any_tools(self):
        self.assertEqual(self.select("Hi Nova, I am bored"), set())

    def test_idea_generation_does_not_receive_any_tools(self):
        self.assertEqual(self.select("Give me three small AI project ideas"), set())

    def test_web_research_receives_only_web_tools(self):
        selected = self.select("Search the web for the latest Qwen releases")
        self.assertEqual(selected, {"web_search", "web_fetch"})

    def test_browser_search_synonyms_receive_web_tools(self):
        for message in (
            "Please Google the latest Qwen coding model",
            "Browse the web for current Ollama support",
            "Find out about recent Qwen releases",
        ):
            with self.subTest(message=message):
                self.assertEqual(self.select(message), {"web_search", "web_fetch"})
    def test_opening_an_installed_app_receives_only_desktop_tool(self):
        self.assertEqual(self.select("Open Chrome"), {"desktop"})
        self.assertEqual(self.select("Launch VS Code"), {"desktop"})
        self.assertEqual(self.select("Open Visual Studio Code"), {"desktop"})

    def test_opening_a_project_file_does_not_select_desktop_control(self):
        selected = self.select("Open README.md")
        self.assertNotIn("desktop", selected)
        self.assertIn("read_file", selected)
    def test_persian_web_search_receives_web_tools(self):
        selected = self.select("توی اینترنت سرچ کن و نتیجه‌ها را خلاصه کن")
        self.assertEqual(selected, {"web_search", "web_fetch"})

    def test_persian_desktop_request_receives_desktop_tool(self):
        selected = self.select("برنامه را روی دسکتاپ باز کن")
        self.assertIn("desktop", selected)

    def test_coding_task_receives_project_tools_not_unrelated_services(self):
        selected = self.select("Let's build a small calculator app")
        self.assertTrue({"read_file", "find_files", "list_files", "write_file", "edit_file", "terminal"} <= selected)
        self.assertFalse({"web_search", "web_fetch", "git", "github", "desktop", "spawn_subagent"} & selected)

    def test_github_issue_task_receives_narrow_github_tools(self):
        selected = self.select("Create a GitHub issue describing the login bug")
        self.assertIn("noviqx_github_create_issue", selected)
        self.assertIn("noviqx_github_list_issues", selected)
        self.assertNotIn("noviqx_github_merge_pull_request", selected)
        self.assertNotIn("write_file", selected)

    def test_git_task_receives_git_capability_only(self):
        selected = self.select("Show me the current git status")
        self.assertIn("git", selected)
        self.assertIn("github", selected)
        self.assertNotIn("web_search", selected)
        self.assertNotIn("write_file", selected)


if __name__ == "__main__":
    unittest.main()
