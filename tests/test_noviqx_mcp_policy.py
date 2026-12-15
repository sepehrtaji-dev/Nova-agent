"""Regression tests for the NoviqX MCP high-impact operation gate."""
import unittest

from integrations.noviqx.mcp_policy import (
    HIGH_IMPACT_OPERATIONS,
    require_operation_enabled,
)


class TestNoviqXMCPPolicy(unittest.TestCase):
    def test_merge_release_and_dispatch_are_denied_by_default(self):
        for operation in (
            "merge_pull_request",
            "create_release",
            "dispatch_workflow",
        ):
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(PermissionError, "disabled"):
                    require_operation_enabled(operation, environ={})

    def test_high_impact_operations_require_exact_operator_allowlist(self):
        env = {
            "NOVIQX_MCP_ALLOWED_HIGH_IMPACT_OPERATIONS":
                "merge_pull_request,create_release"
        }
        require_operation_enabled("merge_pull_request", environ=env)
        require_operation_enabled("create_release", environ=env)
        with self.assertRaises(PermissionError):
            require_operation_enabled("dispatch_workflow", environ=env)

    def test_allowlist_does_not_accept_wildcards_or_substring_matches(self):
        for configured in ("*", "all", "merge", "merge_pull_request_extra"):
            with self.subTest(configured=configured):
                with self.assertRaises(PermissionError):
                    require_operation_enabled(
                        "merge_pull_request",
                        environ={
                            "NOVIQX_MCP_ALLOWED_HIGH_IMPACT_OPERATIONS": configured
                        },
                    )

    def test_read_only_and_non_high_impact_operations_are_unaffected(self):
        require_operation_enabled("get_repository", environ={})
        require_operation_enabled("list_workflow_runs", environ={})

    def test_documented_sensitive_actions_are_all_in_the_gate(self):
        self.assertTrue({
            "merge_pull_request",
            "create_release",
            "dispatch_workflow",
            "rerun_workflow",
            "cancel_workflow_run",
            "submit_pull_request_review",
            "create_pull_request_review_comment",
            "create_issue_comment",
            "delete_file",
        }.issubset(HIGH_IMPACT_OPERATIONS))


if __name__ == "__main__":
    unittest.main()
