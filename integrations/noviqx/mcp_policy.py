"""Operator-controlled gates for high-impact NoviqX MCP actions."""
from __future__ import annotations

import os


HIGH_IMPACT_OPERATIONS = frozenset({
    "merge_pull_request",
    "create_release",
    "dispatch_workflow",
    "rerun_workflow",
    "cancel_workflow_run",
    "submit_pull_request_review",
    "create_pull_request_review_comment",
    "create_issue_comment",
    "delete_file",
})


def require_operation_enabled(operation: str, environ=None) -> None:
    """Deny high-impact operations unless an operator explicitly allowlists them.

    NOVIQX_MCP_ALLOWED_HIGH_IMPACT_OPERATIONS is a comma-separated list of
    exact operation names. The default is deny; there is no wildcard.
    """
    if operation not in HIGH_IMPACT_OPERATIONS:
        return

    env = os.environ if environ is None else environ
    configured = env.get("NOVIQX_MCP_ALLOWED_HIGH_IMPACT_OPERATIONS", "")
    allowed = {
        item.strip()
        for item in configured.split(",")
        if item.strip()
    }
    if operation not in allowed:
        raise PermissionError(
            f"High-impact NoviqX operation '{operation}' is disabled. "
            "An MCP server operator must explicitly add this exact operation "
            "to NOVIQX_MCP_ALLOWED_HIGH_IMPACT_OPERATIONS."
        )
