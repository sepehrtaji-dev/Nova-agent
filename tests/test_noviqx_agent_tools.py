"""Regression tests for the allowlisted NoviqX GitHub agent operation catalogue."""
import base64
import json
import unittest
import urllib.error
from pathlib import Path

from integrations.noviqx.github_api import (
    GitHubAPIError, NOVIQX_AGENT_OPERATIONS, NoviqXGitHub,
)
from integrations.noviqx.registry_tools import NoviqXGitHubTools
from agent.tool_awareness import select_tools_for_request
from tools import load_tools


class Response:
    def __init__(self, payload, status=200):
        self.payload = json.dumps(payload).encode("utf-8")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


class FakeAuth:
    api_root = "https://api.github.com"

    def get_installation_token(self):
        return "installation-token"


class NoviqXAgentOperationTests(unittest.TestCase):
    def test_catalogue_contains_only_fixed_http_routes(self):
        self.assertGreaterEqual(len(NOVIQX_AGENT_OPERATIONS), 35)
        for spec in NOVIQX_AGENT_OPERATIONS.values():
            self.assertIn(spec["method"], {"GET", "POST", "PATCH", "PUT"})
            self.assertTrue(spec["path"].startswith("/repos/") or spec["path"].startswith("/search/"))
            self.assertNotIn("http", spec["path"])

    def test_list_branches_maps_limit_to_per_page(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response([{"name": "main"}])

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        result = client.execute_agent_operation(
            "list_branches", {"repo": "owner/repo", "limit": 25, "page": 2}
        )
        self.assertEqual(result[0]["name"], "main")
        self.assertIn("/repos/owner/repo/branches?", calls[0].full_url)
        self.assertIn("per_page=25", calls[0].full_url)
        self.assertIn("page=2", calls[0].full_url)

    def test_search_code_does_not_require_repository_selector(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response({"items": [{"path": "src/main.py"}]})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        result = client.execute_agent_operation(
            "search_code", {"query": "repo:owner/repo NovaCore", "limit": 5}
        )
        self.assertEqual(result["items"][0]["path"], "src/main.py")
        self.assertIn("/search/code?q=", calls[0].full_url)
        self.assertIn("per_page=5", calls[0].full_url)

    def test_dispatch_workflow_uses_fixed_endpoint_and_json_payload(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response({})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        client.execute_agent_operation(
            "dispatch_workflow",
            {"repo": "owner/repo", "workflow_id": "ci.yml", "ref": "feature/test",
             "inputs": {"target": "smoke"}},
        )
        self.assertEqual(calls[0].method, "POST")
        self.assertTrue(calls[0].full_url.endswith("/actions/workflows/ci.yml/dispatches"))
        self.assertEqual(
            json.loads(calls[0].data.decode("utf-8")),
            {"ref": "feature/test", "inputs": {"target": "smoke"}},
        )

    def test_recursive_tree_query_is_encoded_as_one(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response({"tree": []})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        client.execute_agent_operation(
            "get_tree", {"repo": "owner/repo", "tree_sha": "abc1234", "recursive": True}
        )
        self.assertIn("recursive=true", calls[0].full_url)

    def test_workflow_id_accepts_numeric_ids_and_filename_slugs(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response({"id": 123})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        client.execute_agent_operation("get_workflow", {"repo": "owner/repo", "workflow_id": 123})
        client.execute_agent_operation("get_workflow", {"repo": "owner/repo", "workflow_id": "ci.yml"})
        self.assertTrue(calls[0].full_url.endswith("/actions/workflows/123"))
        self.assertTrue(calls[1].full_url.endswith("/actions/workflows/ci.yml"))

    def test_workflow_id_rejects_booleans_and_non_positive_numbers(self):
        client = NoviqXGitHub(auth=FakeAuth(), opener=lambda *_: self.fail("no request expected"))
        for workflow_id in (True, False, 0, -1, "", "   ", None):
            with self.subTest(workflow_id=workflow_id):
                with self.assertRaises(ValueError):
                    client.execute_agent_operation(
                        "get_workflow", {"repo": "owner/repo", "workflow_id": workflow_id}
                    )

    def test_recursive_false_is_omitted_from_tree_query(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response({"tree": []})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        client.execute_agent_operation(
            "get_tree", {"repo": "owner/repo", "tree_sha": "abc1234", "recursive": False}
        )
        self.assertNotIn("recursive", calls[0].full_url)

    def test_state_enums_are_scoped_to_the_github_operation(self):
        client = NoviqXGitHub(auth=FakeAuth(), opener=lambda *_, **__: Response([]))
        invalid_cases = (
            ("list_pull_requests", {"repo": "owner/repo", "state": "fixed"}),
            ("list_dependabot_alerts", {"repo": "owner/repo", "state": "closed"}),
            ("list_code_scanning_alerts", {"repo": "owner/repo", "state": "resolved"}),
            ("list_secret_scanning_alerts", {"repo": "owner/repo", "state": "dismissed"}),
            ("update_pull_request", {"repo": "owner/repo", "number": 1, "state": "all"}),
            ("create_milestone", {"repo": "owner/repo", "title": "Milestone", "state": "all"}),
        )
        for operation, arguments in invalid_cases:
            with self.subTest(operation=operation, state=arguments["state"]):
                with self.assertRaises(ValueError):
                    client.execute_agent_operation(operation, arguments)

        valid_cases = (
            ("list_pull_requests", {"repo": "owner/repo", "state": "all"}),
            ("list_dependabot_alerts", {"repo": "owner/repo", "state": "auto_dismissed"}),
            ("list_code_scanning_alerts", {"repo": "owner/repo", "state": "fixed"}),
            ("list_secret_scanning_alerts", {"repo": "owner/repo", "state": "resolved"}),
        )
        for operation, arguments in valid_cases:
            with self.subTest(operation=operation, state=arguments["state"]):
                client.execute_agent_operation(operation, arguments)

    def test_arbitrary_operation_and_unknown_arguments_are_rejected(self):
        client = NoviqXGitHub(auth=FakeAuth(), opener=lambda *_: self.fail("no request expected"))
        with self.assertRaises(ValueError):
            client.execute_agent_operation("delete_repository", {"repo": "owner/repo"})
        with self.assertRaises(ValueError):
            client.execute_agent_operation(
                "list_branches", {"repo": "owner/repo", "url": "https://example.com"}
            )

    def test_invalid_repo_and_branch_are_rejected_before_request(self):
        client = NoviqXGitHub(auth=FakeAuth(), opener=lambda *_: self.fail("no request expected"))
        with self.assertRaises(ValueError):
            client.execute_agent_operation("list_branches", {"repo": "../bad"})
        with self.assertRaises(ValueError):
            client.execute_agent_operation(
                "get_branch", {"repo": "owner/repo", "branch": "bad branch"}
            )

    def test_create_file_refuses_to_replace_existing_content(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response({"sha": "existing-blob"})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        with self.assertRaises(GitHubAPIError):
            client.create_file("owner/repo", "README.md", "new", "Create", "main")
        self.assertEqual([call.method for call in calls], ["GET"])

    def test_create_file_writes_only_after_not_found(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            if request.method == "GET":
                raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)
            return Response({"commit": {"sha": "new-commit"}})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        result = client.create_file("owner/repo", "docs/new.md", "hello", "Create", "main")
        self.assertEqual(result["commit"]["sha"], "new-commit")
        self.assertEqual([call.method for call in calls], ["GET", "PUT"])

    def test_delete_file_refuses_stale_blob_sha(self):
        calls = []

        def opener(request, timeout):
            calls.append(request)
            return Response({"sha": "newer-blob"})

        client = NoviqXGitHub(auth=FakeAuth(), opener=opener)
        with self.assertRaises(GitHubAPIError):
            client.delete_file("owner/repo", "README.md", "Delete", "main", "stale-blob")
        self.assertEqual([call.method for call in calls], ["GET"])

    def test_registry_adapters_are_generated_for_every_operation(self):
        fake = type("Fake", (), {
            "execute_agent_operation": lambda self, operation, args: {
                "operation": operation, "args": args,
            }
        })()
        adapter = NoviqXGitHubTools(github=fake)
        for operation in NOVIQX_AGENT_OPERATIONS:
            method = getattr(adapter, operation)
            payload = json.loads(method({"repo": "owner/repo"}))
            self.assertEqual(payload["operation"], operation)

    def test_request_scoping_hides_github_catalogue_from_unrelated_turns(self):
        allowed = {
            "web_search", "read_file", "get_me",
            "noviqx_github_get_repository", "noviqx_github_search_code",
            "noviqx_github_list_issues", "noviqx_github_get_issue",
            "noviqx_github_get_pull_request", "noviqx_github_merge_pull_request",
            "noviqx_github_list_workflow_jobs", "noviqx_github_list_secret_scanning_alerts",
        }
        selected = select_tools_for_request(None, "What is the Sigma notation?", allowed)
        # A stable knowledge question is conversational; the model should not
        # receive web or GitHub tools unless the user asks for fresh research.
        self.assertNotIn("web_search", selected)
        self.assertNotIn("get_me", selected)
        self.assertFalse(any(name.startswith("noviqx_github_") for name in selected))

    def test_request_scoping_exposes_relevant_pr_and_ci_tools(self):
        allowed = {
            "read_file", "get_me",
            "noviqx_github_get_repository", "noviqx_github_search_code",
            "noviqx_github_get_pull_request", "noviqx_github_list_pull_request_files",
            "noviqx_github_merge_pull_request", "noviqx_github_list_workflow_jobs",
            "noviqx_github_dispatch_workflow", "noviqx_github_list_secret_scanning_alerts",
        }
        selected = select_tools_for_request(
            None, "Inspect this GitHub pull request and check its CI workflow jobs.", allowed
        )
        self.assertIn("noviqx_github_get_repository", selected)
        self.assertIn("noviqx_github_get_pull_request", selected)
        self.assertIn("noviqx_github_list_pull_request_files", selected)
        self.assertIn("noviqx_github_list_workflow_jobs", selected)
        self.assertNotIn("noviqx_github_merge_pull_request", selected)
        self.assertNotIn("noviqx_github_dispatch_workflow", selected)
        self.assertNotIn("noviqx_github_list_secret_scanning_alerts", selected)

    def test_live_tool_registry_loads_every_operation(self):
        registry = load_tools()
        for operation in NOVIQX_AGENT_OPERATIONS:
            name = "noviqx_github_" + operation
            self.assertTrue(registry.exists(name), name)
        self.assertTrue(registry.exists("noviqx_github_create_file"))
        self.assertTrue(registry.exists("noviqx_github_delete_file"))

    def test_manifest_registers_each_operation_with_closed_schema(self):
        manifest = json.loads(Path("config/tools.json").read_text(encoding="utf-8"))
        tools = {item["name"]: item for item in manifest["tools"]}
        for operation in NOVIQX_AGENT_OPERATIONS:
            name = "noviqx_github_" + operation
            self.assertIn(name, tools)
            self.assertEqual(tools[name]["method"], operation)
            self.assertFalse(tools[name]["input_schema"].get("additionalProperties", True))
        self.assertIn("noviqx_github_create_file", tools)
        self.assertIn("noviqx_github_delete_file", tools)


    def test_generic_issue_and_repo_mentions_do_not_expose_write_tools(self):
        write_tools = {
            "noviqx_github_create_file",
            "noviqx_github_update_file",
            "noviqx_github_create_branch",
        }
        allowed = {
            "noviqx_github_get_repository",
            "noviqx_github_list_issues",
            "noviqx_github_create_issue",
            *write_tools,
        }
        requests = (
            "Show me this repo.",
            "Find the repository and summarize its details.",
            "List the open issues in this repo.",
            "What issues exist in this repository?",
            "Create an issue in this repo about the bug.",
        )
        for message in requests:
            with self.subTest(message=message):
                selected = select_tools_for_request(None, message, allowed)
                self.assertTrue(write_tools.isdisjoint(selected))

    def test_github_file_and_branch_writes_require_explicit_intent(self):
        allowed = {
            "noviqx_github_get_repository",
            "noviqx_github_create_file",
            "noviqx_github_update_file",
            "noviqx_github_create_branch",
        }
        cases = (
            ("Please create a file in this repo.", "noviqx_github_create_file"),
            ("Update the file in this repository.", "noviqx_github_update_file"),
            ("Create a branch in this repo.", "noviqx_github_create_branch"),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                selected = select_tools_for_request(None, message, allowed)
                self.assertIn(expected, selected)
                self.assertTrue((set(allowed) - {
                    "noviqx_github_get_repository", expected,
                }).isdisjoint(selected))


    def test_prs_plural_exposes_pull_request_tools(self):
        allowed = {
            "noviqx_github_get_repository",
            "noviqx_github_list_pull_requests",
            "noviqx_github_get_pull_request",
            "noviqx_github_merge_pull_request",
        }
        selected = select_tools_for_request(None, "List the open PRs in this repo.", allowed)
        self.assertIn("noviqx_github_list_pull_requests", selected)
        self.assertIn("noviqx_github_get_pull_request", selected)
        self.assertNotIn("noviqx_github_merge_pull_request", selected)

    def test_affirmative_ack_preserves_github_tools_after_confirmation_prompt(self):
        allowed = {
            "noviqx_github_get_repository",
            "noviqx_github_list_pull_requests",
            "noviqx_github_create_pull_request",
        }
        history = [
            {"role": "user", "content": "Can you create a PR in this GitHub repo?"},
            {"role": "assistant", "content": "I can create that pull request. Would you like me to go ahead?"},
        ]
        selected = select_tools_for_request(
            None, "yes, go ahead", allowed, conversation_history=history
        )
        self.assertIn("noviqx_github_get_repository", selected)
        self.assertIn("noviqx_github_create_pull_request", selected)

    def test_prs_plural_is_detected_without_repository_wording(self):
        allowed = {
            "noviqx_github_list_pull_requests",
            "noviqx_github_get_pull_request",
            "noviqx_github_merge_pull_request",
        }
        for message in ("PRs", "List PRs", "Show me the open PRs"):
            with self.subTest(message=message):
                selected = select_tools_for_request(None, message, allowed)
                self.assertIn("noviqx_github_list_pull_requests", selected)
                self.assertNotIn("noviqx_github_merge_pull_request", selected)

    def test_ack_only_inherits_scope_from_adjacent_confirmation_pair(self):
        allowed = {
            "noviqx_github_get_repository",
            "noviqx_github_list_pull_requests",
            "noviqx_github_create_pull_request",
        }
        unrelated_intervening_turn = [
            {"role": "user", "content": "Can you create a PR in this GitHub repo?"},
            {"role": "assistant", "content": "Would you like me to go ahead?"},
            {"role": "user", "content": "What is the weather?"},
            {"role": "assistant", "content": "It is cloudy. Anything else?"},
        ]
        selected = select_tools_for_request(
            None, "yes, go ahead", allowed,
            conversation_history=unrelated_intervening_turn,
        )
        self.assertFalse(any(name.startswith("noviqx_github_") for name in selected))

    def test_ack_does_not_reactivate_completed_github_task(self):
        allowed = {"noviqx_github_get_repository", "noviqx_github_create_pull_request"}
        history = [
            {"role": "user", "content": "Create a PR in this GitHub repo."},
            {"role": "assistant", "content": "Done. The pull request was created successfully."},
        ]
        selected = select_tools_for_request(
            None, "yes, go ahead", allowed, conversation_history=history
        )
        self.assertFalse(any(name.startswith("noviqx_github_") for name in selected))


    def test_request_scoping_never_grants_unallowed_github_tools(self):
        allowed = {"noviqx_github_get_repository"}
        requests = (
            "Who am I on GitHub? Show my permissions.",
            "Create an issue in this repository.",
            "Create a pull request and merge it.",
            "Dispatch the CI workflow.",
            "Publish a release.",
            "Delete this file from the repository.",
            "List repository collaborators.",
            "Rerun the failed workflow.",
        )
        for message in requests:
            with self.subTest(message=message):
                selected = select_tools_for_request(None, message, allowed)
                self.assertLessEqual(selected, allowed)
                self.assertNotIn("get_me", selected)


    def test_merge_tool_requires_explicit_affirmative_merge_intent(self):
        allowed = {"noviqx_github_get_pull_request", "noviqx_github_merge_pull_request"}
        negative_requests = (
            "On GitHub, don't merge.",
            "Do not merge the pull request.",
            "Never merge this PR.",
            "Please don't merge PR #42; only inspect it.",
            "I do not want you to merge it.",
            "The word merge appears in this GitHub discussion.",
        )
        for message in negative_requests:
            with self.subTest(message=message):
                selected = select_tools_for_request(None, message, allowed)
                self.assertNotIn("noviqx_github_merge_pull_request", selected)

        positive_requests = (
            "Merge the pull request.",
            "Please merge PR #42.",
            "On GitHub, merge it.",
            "Merge this PR after checking CI.",
        )
        for message in positive_requests:
            with self.subTest(message=message):
                selected = select_tools_for_request(None, message, allowed)
                self.assertIn("noviqx_github_merge_pull_request", selected)


if __name__ == "__main__":
    unittest.main()
