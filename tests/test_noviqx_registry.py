"""Tests for Nova's ToolRegistry-facing NoviqX GitHub tools."""
import json
import unittest

from agent.verifier import Verifier
from integrations.noviqx.registry_tools import NoviqXGitHubTools
from tools import load_tools
from tools.registry import ToolRegistry


class FakeGitHub:
    def __init__(self):
        self.updated = None

    def get_repository(self, repo):
        return {"full_name": repo, "default_branch": "main"}

    def list_issues(self, repo, state="open", limit=10):
        return [{"number": 7, "title": "Example issue", "state": state}]

    def get_pull_request(self, repo, number):
        return {"number": number, "state": "open", "base": {"ref": "main"}}

    def list_workflow_runs(self, repo, limit=10):
        return {"total_count": 1, "workflow_runs": [{"id": 123}]}

    def create_branch(self, repo, branch, from_branch="main"):
        return {"ref": f"refs/heads/{branch}", "source": from_branch}

    def create_issue(self, repo, title, body=""):
        return {"number": 8, "title": title, "body": body, "html_url": f"https://github.com/{repo}/issues/8"}

    def create_pull_request(self, repo, title, head, base="main", body=""):
        return {"number": 9, "title": title, "head": head, "base": base, "draft": True}

    def get_file(self, repo, path, branch):
        return {
            "path": path,
            "sha": "blob-sha",
            "content": self.updated["content"] if self.updated else "2.1\n",
            "size_bytes": len((self.updated["content"] if self.updated else "2.1\n").encode("utf-8")),
            "http_status": 200,
            "html_url": f"https://github.com/{repo}/blob/{branch}/{path}",
        }

    def put_file(self, repo, path, content, message, branch, expected_sha=None):
        self.updated = {
            "repo": repo,
            "path": path,
            "content": content,
            "message": message,
            "branch": branch,
            "expected_sha": expected_sha,
        }
        return {
            "commit": {"sha": "0123456789abcdef0123456789abcdef01234567"},
            "content": {"sha": "new-blob-sha"},
        }

    def get_commit(self, repo, commit_sha):
        return {"author": {"login": "noviqx[bot]"}}

    def get_me(self):
        return {
            "identity_type": "github_app_installation",
            "app": {"slug": "noviqx", "bot_login": "noviqx[bot]"},
            "installation": {
                "account": {"login": "sepehrtaji-dev", "type": "User"},
                "permissions": {"contents": "write"},
            },
        }


class TestNoviqXRegistryTools(unittest.TestCase):
    def setUp(self):
        self.github = FakeGitHub()
        self.adapter = NoviqXGitHubTools(github=self.github)

    def test_get_me_returns_the_connected_installation_account(self):
        result = json.loads(self.adapter.get_me("{}"))
        self.assertEqual(result["identity_type"], "github_app_installation")
        self.assertEqual(result["installation"]["account"]["login"], "sepehrtaji-dev")
        self.assertEqual(result["app"]["bot_login"], "noviqx[bot]")

    def test_repository_issue_pr_actions_and_write_tools_are_exposed(self):
        repository = json.loads(self.adapter.get_repository({"repo": "owner/repo"}))
        issues = json.loads(self.adapter.list_issues({"repo": "owner/repo"}))
        pull_request = json.loads(self.adapter.get_pull_request({"repo": "owner/repo", "number": 4}))
        runs = json.loads(self.adapter.list_workflow_runs({"repo": "owner/repo"}))
        branch = json.loads(self.adapter.create_branch({
            "repo": "owner/repo", "branch": "feature/demo",
        }))
        issue = json.loads(self.adapter.create_issue({
            "repo": "owner/repo", "title": "Bug report",
        }))
        pull_request_created = json.loads(self.adapter.create_pull_request({
            "repo": "owner/repo", "title": "Feature", "head": "feature/demo",
        }))

        self.assertEqual(repository["default_branch"], "main")
        self.assertEqual(issues[0]["number"], 7)
        self.assertEqual(pull_request["number"], 4)
        self.assertEqual(runs["workflow_runs"][0]["id"], 123)
        self.assertEqual(branch["ref"], "refs/heads/feature/demo")
        self.assertEqual(issue["number"], 8)
        self.assertTrue(pull_request_created["draft"])

    def test_get_file_returns_remote_content_and_sha(self):
        result = json.loads(self.adapter.get_file({
            "repo": "sepehrtaji-dev/Nova-agent",
            "path": "version.txt",
            "branch": "main",
        }))
        self.assertEqual(result["content"], "2.1\n")
        self.assertEqual(result["sha"], "blob-sha")
        self.assertEqual(result["size_bytes"], len("2.1\n".encode("utf-8")))
        self.assertEqual(result["http_status"], 200)

    def test_update_file_passes_expected_sha_and_returns_commit(self):
        result = json.loads(self.adapter.update_file({
            "repo": "sepehrtaji-dev/Nova-agent",
            "path": "version.txt",
            "content": "2.2\n",
            "message": "Bump version to 2.2",
            "branch": "main",
            "expected_sha": "blob-sha",
        }))
        self.assertEqual(self.github.updated["expected_sha"], "blob-sha")
        self.assertEqual(result["commit_sha"], "0123456789abcdef0123456789abcdef01234567")

    def test_update_file_requires_expected_sha(self):
        with self.assertRaises(ValueError):
            self.adapter.update_file({
                "repo": "sepehrtaji-dev/Nova-agent",
                "path": "version.txt",
                "content": "2.2\n",
                "message": "Bump version to 2.2",
                "branch": "main",
            })

    def test_verifier_confirms_remote_content_and_bot_author(self):
        registry = ToolRegistry()
        registry.register(
            "noviqx_github_update_file",
            "Update remote GitHub file",
            self.adapter.update_file,
            capability="git",
            verifier_method="_verify_noviqx_github_update_file",
        )
        verifier = Verifier(registry)
        tool_input = {
            "repo": "sepehrtaji-dev/Nova-agent",
            "path": "version.txt",
            "content": "2.2\n",
            "message": "Bump version to 2.2",
            "branch": "main",
            "expected_sha": "blob-sha",
        }
        result_payload = self.adapter.update_file(tool_input)
        result = verifier.verify(
            "noviqx_github_update_file",
            json.dumps(tool_input),
            result_payload,
        )
        self.assertTrue(result.confirmed(), result.message)
        self.assertIn("noviqx[bot]", result.evidence)


    def test_verifier_rejects_a_different_github_app_bot(self):
        github = FakeGitHub()
        github.get_commit = lambda repo, commit_sha: {
            "author": {"login": "another-app[bot]"}
        }
        adapter = NoviqXGitHubTools(github=github)
        registry = ToolRegistry()
        registry.register(
            "noviqx_github_update_file",
            "Update remote GitHub file",
            adapter.update_file,
            capability="git",
            verifier_method="_verify_noviqx_github_update_file",
        )
        verifier = Verifier(registry)
        tool_input = {
            "repo": "sepehrtaji-dev/Nova-agent",
            "path": "version.txt",
            "content": "2.2\\n",
            "message": "Bump version to 2.2",
            "branch": "main",
            "expected_sha": "blob-sha",
        }
        result = verifier.verify(
            "noviqx_github_update_file",
            json.dumps(tool_input),
            adapter.update_file(tool_input),
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("noviqx[bot]", result.message)

    def test_noviqx_tools_are_loaded_from_the_live_manifest(self):
        registry = load_tools()
        for name in (
            "get_me",
            "noviqx_github_get_repository",
            "noviqx_github_list_issues",
            "noviqx_github_get_pull_request",
            "noviqx_github_list_workflow_runs",
            "noviqx_github_create_branch",
            "noviqx_github_create_issue",
            "noviqx_github_create_pull_request",
            "noviqx_github_get_file",
            "noviqx_github_update_file",
        ):
            self.assertTrue(registry.exists(name), name)
        self.assertTrue(registry.exists("noviqx_github_update_file"))
        self.assertEqual(registry.get_capability("get_me"), "git")
        self.assertEqual(
            registry.get_capability("noviqx_github_update_file"),
            "git",
        )


if __name__ == "__main__":
    unittest.main()
