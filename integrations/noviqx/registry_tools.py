"""ToolRegistry adapter for the NoviqX GitHub App integration.

The MCP stdio server and Nova's native ToolRegistry share the same REST client.
Nova does not launch a second agent or hardcode GitHub-specific routing: the
model selects these registered tools through the normal tool-call loop.
"""
from __future__ import annotations

import json

from integrations.noviqx.github_api import NoviqXGitHub, NOVIQX_AGENT_OPERATIONS


class NoviqXGitHubTools:
    """Expose bounded GitHub App operations using Nova's existing tool contract."""

    def __init__(self, github=None):
        self.github = github or NoviqXGitHub()

    @staticmethod
    def _parse_input(input_data):
        if isinstance(input_data, dict):
            return dict(input_data)
        if isinstance(input_data, str):
            try:
                parsed = json.loads(input_data)
            except json.JSONDecodeError as exc:
                raise ValueError("Tool input must be a JSON object.") from exc
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("Tool input must be a JSON object.")

    @staticmethod
    def _required_text(data, name):
        value = data.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
        return value

    def get_me(self, input_data=None):
        """Return NoviqX's GitHub App identity and installed account details."""
        if input_data not in (None, "", {}):
            self._parse_input(input_data)
        return json.dumps(self.github.get_me(), ensure_ascii=False)

    def get_repository(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        return json.dumps(self.github.get_repository(repo), ensure_ascii=False)

    def list_issues(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        state = data.get("state", "open")
        limit = data.get("limit", 10)
        if state not in {"open", "closed", "all"}:
            raise ValueError("state must be open, closed, or all.")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer.")
        return json.dumps(self.github.list_issues(repo, state, limit), ensure_ascii=False)

    def get_pull_request(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        number = data.get("number")
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise ValueError("number must be a positive integer.")
        return json.dumps(self.github.get_pull_request(repo, number), ensure_ascii=False)

    def list_workflow_runs(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        limit = data.get("limit", 10)
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer.")
        return json.dumps(self.github.list_workflow_runs(repo, limit), ensure_ascii=False)

    def create_branch(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        branch = self._required_text(data, "branch")
        from_branch = data.get("from_branch", "main")
        if not isinstance(from_branch, str) or not from_branch.strip():
            raise ValueError("from_branch must be a non-empty string.")
        return json.dumps(
            self.github.create_branch(repo, branch, from_branch), ensure_ascii=False,
        )

    def create_issue(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        title = self._required_text(data, "title")
        body = data.get("body", "")
        if not isinstance(body, str):
            raise ValueError("body must be text.")
        return json.dumps(self.github.create_issue(repo, title, body), ensure_ascii=False)

    def create_pull_request(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        title = self._required_text(data, "title")
        head = self._required_text(data, "head")
        base = data.get("base", "main")
        body = data.get("body", "")
        if not isinstance(base, str) or not base.strip():
            raise ValueError("base must be a non-empty string.")
        if not isinstance(body, str):
            raise ValueError("body must be text.")
        return json.dumps(
            self.github.create_pull_request(repo, title, head, base, body),
            ensure_ascii=False,
        )

    def get_file(self, input_data):
        """Input: repo, path, branch. Returns the remote UTF-8 content and blob SHA."""
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        path = self._required_text(data, "path")
        branch = data.get("branch", "main")
        if not isinstance(branch, str) or not branch.strip():
            raise ValueError("branch must be a non-empty string.")
        result = self.github.get_file(repo, path, branch)
        return json.dumps(result, ensure_ascii=False)

    def update_file(self, input_data):
        """Input: repo, path, content, message, branch, expected_sha. Updates only the version read."""
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        path = self._required_text(data, "path")
        content = data.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be a string.")
        message = self._required_text(data, "message")
        branch = self._required_text(data, "branch")
        expected_sha = self._required_text(data, "expected_sha")

        result = self.github.put_file(
            repo, path, content, message, branch, expected_sha=expected_sha
        )
        commit = result.get("commit") if isinstance(result, dict) else {}
        file_data = result.get("content") if isinstance(result, dict) else {}
        return json.dumps({
            "path": path,
            "branch": branch,
            "commit_sha": commit.get("sha") if isinstance(commit, dict) else None,
            "content_sha": file_data.get("sha") if isinstance(file_data, dict) else None,
            "html_url": file_data.get("html_url") if isinstance(file_data, dict) else None,
        }, ensure_ascii=False)


    def create_file(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        path = self._required_text(data, "path")
        content = data.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be a string.")
        message = self._required_text(data, "message")
        branch = self._required_text(data, "branch")
        result = self.github.create_file(repo, path, content, message, branch)
        commit = result.get("commit") if isinstance(result, dict) else {}
        file_data = result.get("content") if isinstance(result, dict) else {}
        return json.dumps({
            "path": path, "branch": branch,
            "commit_sha": commit.get("sha") if isinstance(commit, dict) else None,
            "content_sha": file_data.get("sha") if isinstance(file_data, dict) else None,
            "html_url": file_data.get("html_url") if isinstance(file_data, dict) else None,
        }, ensure_ascii=False)

    def delete_file(self, input_data):
        data = self._parse_input(input_data)
        repo = self._required_text(data, "repo")
        path = self._required_text(data, "path")
        message = self._required_text(data, "message")
        branch = self._required_text(data, "branch")
        expected_sha = self._required_text(data, "expected_sha")
        result = self.github.delete_file(repo, path, message, branch, expected_sha)
        commit = result.get("commit") if isinstance(result, dict) else {}
        return json.dumps({
            "path": path, "branch": branch,
            "commit_sha": commit.get("sha") if isinstance(commit, dict) else None,
        }, ensure_ascii=False)


def _make_agent_operation_method(operation):
    """Create a stable ToolRegistry method for one fixed allowlisted operation."""
    def _operation(self, input_data):
        data = self._parse_input(input_data)
        result = self.github.execute_agent_operation(operation, data)
        return json.dumps(result, ensure_ascii=False)
    _operation.__name__ = operation
    _operation.__doc__ = f"Run the allowlisted NoviqX GitHub {operation.replace('_', ' ')} operation."
    return _operation


# ToolRegistry resolves methods by name. Each method still delegates to a fixed
# server-side operation; no model-provided URL, HTTP method, or endpoint is accepted.
for _operation_name in NOVIQX_AGENT_OPERATIONS:
    setattr(
        NoviqXGitHubTools,
        _operation_name,
        _make_agent_operation_method(_operation_name),
    )
