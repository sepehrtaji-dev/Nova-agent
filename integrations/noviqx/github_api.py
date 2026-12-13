"""Small GitHub REST client authenticated as the NoviqX installation."""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.parse
import urllib.request

from integrations.noviqx.auth import GitHubAppAuth

# method/path templates are fixed here; model input can never supply an API URL.
NOVIQX_AGENT_OPERATIONS = {
    "search_code": {"method":"GET","path":"/search/code","required":["query"],"optional":["limit","page"],"query_fields":{"query":"q","limit":"per_page","page":"page"}},
    "list_branches": {"method":"GET","path":"/repos/{repo}/branches","required":["repo"],"optional":["limit","page"],"path_fields":["repo"],"query_fields":{"limit":"per_page","page":"page"}},
    "get_branch": {"method":"GET","path":"/repos/{repo}/branches/{branch}","required":["repo","branch"],"path_fields":["repo","branch"]},
    "list_commits": {"method":"GET","path":"/repos/{repo}/commits","required":["repo"],"optional":["ref","path","since","until","limit","page"],"path_fields":["repo"],"query_fields":{"ref":"sha","path":"path","since":"since","until":"until","limit":"per_page","page":"page"}},
    "list_tags": {"method":"GET","path":"/repos/{repo}/tags","required":["repo"],"optional":["limit","page"],"path_fields":["repo"],"query_fields":{"limit":"per_page","page":"page"}},
    "compare_commits": {"method":"GET","path":"/repos/{repo}/compare/{base}...{head}","required":["repo","base","head"],"path_fields":["repo","base","head"]},
    "get_tree": {"method":"GET","path":"/repos/{repo}/git/trees/{tree_sha}","required":["repo","tree_sha"],"optional":["recursive"],"path_fields":["repo","tree_sha"],"query_fields":{"recursive":"recursive"}},
    "get_issue": {"method":"GET","path":"/repos/{repo}/issues/{number}","required":["repo","number"],"path_fields":["repo","number"]},
    "update_issue": {"method":"PATCH","path":"/repos/{repo}/issues/{number}","required":["repo","number"],"optional":["title","body","state","state_reason","labels","assignees","milestone"],"path_fields":["repo","number"],"payload_fields":["title","body","state","state_reason","labels","assignees","milestone"]},
    "list_issue_comments": {"method":"GET","path":"/repos/{repo}/issues/{number}/comments","required":["repo","number"],"optional":["limit","page"],"path_fields":["repo","number"],"query_fields":{"limit":"per_page","page":"page"}},
    "create_issue_comment": {"method":"POST","path":"/repos/{repo}/issues/{number}/comments","required":["repo","number","body"],"path_fields":["repo","number"],"payload_fields":["body"]},
    "add_issue_labels": {"method":"POST","path":"/repos/{repo}/issues/{number}/labels","required":["repo","number","labels"],"path_fields":["repo","number"],"payload_fields":["labels"]},
    "add_issue_assignees": {"method":"POST","path":"/repos/{repo}/issues/{number}/assignees","required":["repo","number","assignees"],"path_fields":["repo","number"],"payload_fields":["assignees"]},
    "list_labels": {"method":"GET","path":"/repos/{repo}/labels","required":["repo"],"optional":["limit","page"],"path_fields":["repo"],"query_fields":{"limit":"per_page","page":"page"}},
    "list_milestones": {"method":"GET","path":"/repos/{repo}/milestones","required":["repo"],"optional":["state","limit","page"],"path_fields":["repo"],"query_fields":{"state":"state","limit":"per_page","page":"page"}},
    "create_milestone": {"method":"POST","path":"/repos/{repo}/milestones","required":["repo","title"],"optional":["description","due_on","state"],"path_fields":["repo"],"payload_fields":["title","description","due_on","state"]},
    "list_pull_requests": {"method":"GET","path":"/repos/{repo}/pulls","required":["repo"],"optional":["state","sort","direction","base","head","limit","page"],"path_fields":["repo"],"query_fields":{"state":"state","sort":"sort","direction":"direction","base":"base","head":"head","limit":"per_page","page":"page"}},
    "list_pull_request_files": {"method":"GET","path":"/repos/{repo}/pulls/{number}/files","required":["repo","number"],"optional":["limit","page"],"path_fields":["repo","number"],"query_fields":{"limit":"per_page","page":"page"}},
    "list_pull_request_commits": {"method":"GET","path":"/repos/{repo}/pulls/{number}/commits","required":["repo","number"],"optional":["limit","page"],"path_fields":["repo","number"],"query_fields":{"limit":"per_page","page":"page"}},
    "list_pull_request_reviews": {"method":"GET","path":"/repos/{repo}/pulls/{number}/reviews","required":["repo","number"],"optional":["limit","page"],"path_fields":["repo","number"],"query_fields":{"limit":"per_page","page":"page"}},
    "list_pull_request_review_comments": {"method":"GET","path":"/repos/{repo}/pulls/{number}/comments","required":["repo","number"],"optional":["limit","page"],"path_fields":["repo","number"],"query_fields":{"limit":"per_page","page":"page"}},
    "submit_pull_request_review": {"method":"POST","path":"/repos/{repo}/pulls/{number}/reviews","required":["repo","number","event"],"optional":["body","comments"],"path_fields":["repo","number"],"payload_fields":["event","body","comments"]},
    "create_pull_request_review_comment": {"method":"POST","path":"/repos/{repo}/pulls/{number}/comments","required":["repo","number","body","path","line","side"],"optional":["start_line","start_side","commit_id"],"path_fields":["repo","number"],"payload_fields":["body","path","line","side","start_line","start_side","commit_id"]},
    "update_pull_request": {"method":"PATCH","path":"/repos/{repo}/pulls/{number}","required":["repo","number"],"optional":["title","body","state","base","maintainer_can_modify"],"path_fields":["repo","number"],"payload_fields":["title","body","state","base","maintainer_can_modify"]},
    "merge_pull_request": {"method":"PUT","path":"/repos/{repo}/pulls/{number}/merge","required":["repo","number"],"optional":["merge_method","commit_title","commit_message","sha"],"path_fields":["repo","number"],"payload_fields":["merge_method","commit_title","commit_message","sha"]},
    "list_workflows": {"method":"GET","path":"/repos/{repo}/actions/workflows","required":["repo"],"optional":["limit","page"],"path_fields":["repo"],"query_fields":{"limit":"per_page","page":"page"}},
    "get_workflow": {"method":"GET","path":"/repos/{repo}/actions/workflows/{workflow_id}","required":["repo","workflow_id"],"path_fields":["repo","workflow_id"]},
    "get_workflow_run": {"method":"GET","path":"/repos/{repo}/actions/runs/{run_id}","required":["repo","run_id"],"path_fields":["repo","run_id"]},
    "list_workflow_jobs": {"method":"GET","path":"/repos/{repo}/actions/runs/{run_id}/jobs","required":["repo","run_id"],"optional":["limit","page"],"path_fields":["repo","run_id"],"query_fields":{"limit":"per_page","page":"page"}},
    "rerun_workflow": {"method":"POST","path":"/repos/{repo}/actions/runs/{run_id}/rerun","required":["repo","run_id"],"path_fields":["repo","run_id"]},
    "cancel_workflow_run": {"method":"POST","path":"/repos/{repo}/actions/runs/{run_id}/cancel","required":["repo","run_id"],"path_fields":["repo","run_id"]},
    "dispatch_workflow": {"method":"POST","path":"/repos/{repo}/actions/workflows/{workflow_id}/dispatches","required":["repo","workflow_id","ref"],"optional":["inputs"],"path_fields":["repo","workflow_id"],"payload_fields":["ref","inputs"]},
    "list_releases": {"method":"GET","path":"/repos/{repo}/releases","required":["repo"],"optional":["limit","page"],"path_fields":["repo"],"query_fields":{"limit":"per_page","page":"page"}},
    "get_latest_release": {"method":"GET","path":"/repos/{repo}/releases/latest","required":["repo"],"path_fields":["repo"]},
    "create_release": {"method":"POST","path":"/repos/{repo}/releases","required":["repo","tag_name"],"optional":["name","body","draft","prerelease","target_commitish"],"path_fields":["repo"],"payload_fields":["tag_name","name","body","draft","prerelease","target_commitish"]},
    "list_dependabot_alerts": {"method":"GET","path":"/repos/{repo}/dependabot/alerts","required":["repo"],"optional":["state","limit","page"],"path_fields":["repo"],"query_fields":{"state":"state","limit":"per_page","page":"page"}},
    "list_code_scanning_alerts": {"method":"GET","path":"/repos/{repo}/code-scanning/alerts","required":["repo"],"optional":["state","tool_name","limit","page"],"path_fields":["repo"],"query_fields":{"state":"state","tool_name":"tool_name","limit":"per_page","page":"page"}},
    "list_secret_scanning_alerts": {"method":"GET","path":"/repos/{repo}/secret-scanning/alerts","required":["repo"],"optional":["state","limit","page"],"path_fields":["repo"],"query_fields":{"state":"state","limit":"per_page","page":"page"}},
    "list_repository_collaborators": {"method":"GET","path":"/repos/{repo}/collaborators","required":["repo"],"optional":["affiliation","permission","limit","page"],"path_fields":["repo"],"query_fields":{"affiliation":"affiliation","permission":"permission","limit":"per_page","page":"page"}},
    "search_repositories": {"method":"GET","path":"/search/repositories","required":["query"],"optional":["limit","page"],"query_fields":{"query":"q","limit":"per_page","page":"page"}},
    "get_commit": {"method":"GET","path":"/repos/{repo}/commits/{commit_sha}","required":["repo","commit_sha"],"path_fields":["repo","commit_sha"]},
    "list_check_runs_for_ref": {"method":"GET","path":"/repos/{repo}/commits/{ref}/check-runs","required":["repo","ref"],"optional":["limit","page"],"path_fields":["repo","ref"],"query_fields":{"limit":"per_page","page":"page"}},
    "list_commit_statuses": {"method":"GET","path":"/repos/{repo}/commits/{ref}/statuses","required":["repo","ref"],"optional":["limit","page"],"path_fields":["repo","ref"],"query_fields":{"limit":"per_page","page":"page"}},
    "get_commit_combined_status": {"method":"GET","path":"/repos/{repo}/commits/{ref}/status","required":["repo","ref"],"path_fields":["repo","ref"]},
    "list_workflow_run_artifacts": {"method":"GET","path":"/repos/{repo}/actions/runs/{run_id}/artifacts","required":["repo","run_id"],"optional":["limit","page"],"path_fields":["repo","run_id"],"query_fields":{"limit":"per_page","page":"page"}}
}


_REPO_PART = re.compile(r"^[A-Za-z0-9_.-]+$")


class GitHubAPIError(RuntimeError):
    """A sanitized GitHub REST API error with a machine-readable HTTP status."""

    def __init__(self, message, *, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class NoviqXGitHub:
    def __init__(self, auth=None, *, opener=None):
        self.auth = auth or GitHubAppAuth()
        self._opener = opener or urllib.request.urlopen

    @staticmethod
    def _repo(repo):
        parts = str(repo).split("/")
        if len(parts) != 2 or not all(_REPO_PART.fullmatch(p) for p in parts):
            raise ValueError("repo must be owner/name.")
        if any(p in {".", ".."} for p in parts):
            raise ValueError("repo must be owner/name.")
        return "/".join(parts)

    def request(self, method, path, *, payload=None, query=None, include_status=False, as_app=False):
        if (not isinstance(path, str) or not path.startswith("/")
                or path.startswith("//") or ".." in path.split("/")
                or any(ord(char) < 32 for char in path)):
            raise ValueError("Invalid GitHub API path.")
        url = self.auth.api_root + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        body = json.dumps(payload).encode("utf-8") if payload is not None else None

        for attempt in range(2):
            # App-level endpoints require an App JWT; ordinary repository calls
            # continue to use the scoped installation access token.
            token = (
                self.auth.create_app_jwt()
                if as_app else self.auth.get_installation_token()
            )
            request = urllib.request.Request(
                url, data=body, method=method.upper(),
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {token}",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "Content-Type": "application/json",
                    "User-Agent": "Nova-NoviqX-MCP",
                },
            )
            try:
                with self._opener(request, timeout=30) as response:
                    raw = response.read()
                    result = json.loads(raw.decode("utf-8")) if raw else {}
                    if include_status:
                        status = getattr(response, "status", None)
                        if status is None:
                            getcode = getattr(response, "getcode", None)
                            status = getcode() if callable(getcode) else None
                        return result, status
                    return result
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    if as_app:
                        continue
                    invalidate = getattr(self.auth, "invalidate_token", None)
                    if callable(invalidate):
                        invalidate(token)
                        continue
                raise GitHubAPIError(
                    f"GitHub API request failed with HTTP {exc.code}.",
                    status_code=exc.code,
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                raise GitHubAPIError(
                    f"GitHub API request failed ({type(exc).__name__})."
                ) from exc

        raise GitHubAPIError("GitHub API request failed after token refresh.")

    def get_me(self):
        """Return the authenticated NoviqX App and its installation account.

        GitHub App installation credentials identify the App installation, not
        the human who installed it. This endpoint uses the App JWT to read the
        installation target and its granted permissions.
        """
        installation_id = str(getattr(self.auth, "installation_id", "") or "").strip()
        if not installation_id.isdigit():
            raise ValueError("A numeric NoviqX installation ID is required.")
        data = self.request(
            "GET", f"/app/installations/{installation_id}", as_app=True,
        )
        if not isinstance(data, dict):
            raise GitHubAPIError("GitHub returned invalid installation metadata.")
        account = data.get("account")
        if not isinstance(account, dict) or not account.get("login"):
            raise GitHubAPIError("GitHub installation metadata did not include its account.")
        app_slug = str(data.get("app_slug") or "").strip()
        return {
            "identity_type": "github_app_installation",
            "app": {
                "id": data.get("app_id"),
                "slug": app_slug or None,
                "bot_login": f"{app_slug}[bot]" if app_slug else None,
            },
            "installation": {
                "id": data.get("id"),
                "account": {
                    "id": account.get("id"),
                    "login": str(account.get("login")),
                    "type": str(account.get("type") or data.get("target_type") or ""),
                    "html_url": account.get("html_url"),
                    "avatar_url": account.get("avatar_url"),
                },
                "target_type": data.get("target_type"),
                "repository_selection": data.get("repository_selection"),
                "permissions": data.get("permissions") if isinstance(data.get("permissions"), dict) else {},
                "events": data.get("events") if isinstance(data.get("events"), list) else [],
                "suspended_at": data.get("suspended_at"),
            },
        }

    def get_repository(self, repo):
        return self.request("GET", f"/repos/{self._repo(repo)}")

    def list_issues(self, repo, state="open", limit=10):
        if state not in {"open", "closed", "all"}:
            raise ValueError("state must be open, closed, or all.")
        try:
            requested = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("limit must be a positive integer.") from exc
        if isinstance(limit, bool) or requested < 1:
            raise ValueError("limit must be a positive integer.")
        requested = min(requested, 50)
        per_page = 50
        endpoint = f"/repos/{self._repo(repo)}/issues"
        issues = []
        page = 1
        # The Issues endpoint includes pull requests. Continue paging after
        # filtering so PR-heavy pages cannot hide real issues on later pages.
        while len(issues) < requested:
            items = self.request(
                "GET", endpoint,
                query={"state": state, "per_page": per_page, "page": page},
            )
            if not isinstance(items, list):
                raise GitHubAPIError("GitHub returned an invalid issues collection.")
            issues.extend(
                item for item in items
                if isinstance(item, dict) and "pull_request" not in item
            )
            if len(items) < per_page:
                break
            page += 1
        return issues[:requested]

    def get_pull_request(self, repo, number):
        if int(number) < 1:
            raise ValueError("number must be positive.")
        return self.request("GET", f"/repos/{self._repo(repo)}/pulls/{int(number)}")

    def list_workflow_runs(self, repo, limit=10):
        return self.request("GET", f"/repos/{self._repo(repo)}/actions/runs",
                            query={"per_page": max(1, min(int(limit), 50))})

    def create_branch(self, repo, branch, from_branch="main"):
        safe_repo = self._repo(repo)
        branch = self._safe_branch(branch)
        from_branch = self._safe_branch(from_branch)
        source_ref = urllib.parse.quote(from_branch, safe="")
        source = self.request("GET", f"/repos/{safe_repo}/git/ref/heads/{source_ref}")
        sha = source.get("object", {}).get("sha")
        if not isinstance(sha, str):
            raise GitHubAPIError("GitHub did not return the source branch SHA.")
        return self.request("POST", f"/repos/{safe_repo}/git/refs",
                            payload={"ref": f"refs/heads/{branch}", "sha": sha})

    def create_issue(self, repo, title, body=""):
        if not title.strip():
            raise ValueError("Issue title cannot be empty.")
        return self.request("POST", f"/repos/{self._repo(repo)}/issues",
                            payload={"title": title[:256], "body": body[:60000]})

    def create_pull_request(self, repo, title, head, base="main", body=""):
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title is required.")
        if not isinstance(head, str) or not head.strip():
            raise ValueError("head branch is required.")
        if not isinstance(base, str) or not base.strip():
            raise ValueError("base branch is required.")
        # GitHub accepts owner:branch for a head in a fork; validate both parts.
        if ":" in head:
            owner, head_branch = head.split(":", 1)
            if not _REPO_PART.fullmatch(owner):
                raise ValueError("head must be a branch or owner:branch.")
            self._safe_branch(head_branch)
        else:
            self._safe_branch(head)
        base = self._safe_branch(base)
        if not isinstance(body, str):
            raise ValueError("body must be text.")
        return self.request("POST", f"/repos/{self._repo(repo)}/pulls",
                            payload={"title": title[:256], "head": head, "base": base,
                                     "body": body[:60000], "draft": True})

    @staticmethod
    def _safe_file_path(path):
        if (not isinstance(path, str) or not path.strip()
                or path.startswith("/") or "\\" in path
                or any(ord(char) < 32 for char in path)
                or any(part in {"", ".", ".."} for part in path.split("/"))):
            raise ValueError("path must be a safe repository-relative file path.")
        return path

    @staticmethod
    def _safe_branch(branch):
        if (not isinstance(branch, str) or not branch.strip()
                or branch.startswith("/") or branch.endswith("/")
                or branch.startswith("-") or branch.endswith(".")
                or ".." in branch or "//" in branch or "@{" in branch
                or any(char in branch for char in " ~^:?*[\\\\")
                or any(ord(char) < 32 for char in branch)
                or any(part.startswith(".") or part.endswith(".lock")
                       for part in branch.split("/"))):
            raise ValueError("branch must be a valid non-empty branch name.")
        return branch

    def get_file(self, repo, path, branch="main"):
        """Read a repository file and return decoded UTF-8 content plus its blob SHA."""
        safe_repo = self._repo(repo)
        path = self._safe_file_path(path)
        branch = self._safe_branch(branch)
        encoded_path = urllib.parse.quote(path, safe="/")
        data, http_status = self.request(
            "GET", f"/repos/{safe_repo}/contents/{encoded_path}",
            query={"ref": branch},
            include_status=True,
        )
        if not isinstance(data, dict) or data.get("type") != "file":
            raise GitHubAPIError("GitHub did not return a regular file.")
        raw_content = data.get("content")
        if not isinstance(raw_content, str):
            raise GitHubAPIError("GitHub did not return file content.")
        try:
            encoding = data.get("encoding")
            if encoding == "base64":
                content = base64.b64decode(raw_content).decode("utf-8")
            elif encoding in {"utf-8", "utf8"}:
                content = raw_content
            else:
                raise GitHubAPIError(
                    "GitHub did not provide inline UTF-8 content for this file; "
                    "the file may exceed the Contents API size limit."
                )
        except (ValueError, UnicodeDecodeError) as exc:
            raise GitHubAPIError("GitHub returned file content that is not valid UTF-8.") from exc
        sha = data.get("sha")
        if not isinstance(sha, str) or not sha:
            raise GitHubAPIError("GitHub did not return the file blob SHA.")
        return {
            "path": data.get("path", path),
            "sha": sha,
            "content": content,
            "size_bytes": len(content.encode("utf-8")),
            "http_status": http_status,
            "html_url": data.get("html_url"),
        }


    # Explicitly allowlisted operations used by Nova's GitHub agent tools.
    # This is deliberately not an arbitrary URL/proxy interface.
    def execute_agent_operation(self, operation, arguments):
        spec = NOVIQX_AGENT_OPERATIONS.get(operation)
        if spec is None:
            raise ValueError("Unsupported NoviqX GitHub operation.")
        if not isinstance(arguments, dict):
            raise ValueError("Operation arguments must be an object.")
        allowed = set(spec.get("required", ())) | set(spec.get("optional", ()))
        unknown = set(arguments) - allowed
        if unknown:
            raise ValueError("Unsupported argument(s): " + ", ".join(sorted(unknown)))
        missing = [key for key in spec.get("required", ()) if key not in arguments]
        if missing:
            raise ValueError("Missing required argument(s): " + ", ".join(missing))

        values = {}
        for key in set(spec.get("required", ())) | set(spec.get("optional", ())):
            if key not in arguments:
                continue
            value = arguments[key]
            if key == "repo":
                values[key] = self._repo(value)
            elif key in {"number", "run_id", "job_id"}:
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{key} must be a positive integer.")
                values[key] = str(value)
            elif key == "workflow_id":
                if isinstance(value, bool):
                    raise ValueError("workflow_id must be a positive integer or non-empty workflow filename.")
                if isinstance(value, int):
                    if value < 1:
                        raise ValueError("workflow_id must be a positive integer or non-empty workflow filename.")
                    values[key] = str(value)
                elif isinstance(value, str) and value.strip():
                    values[key] = value.strip()
                else:
                    raise ValueError("workflow_id must be a positive integer or non-empty workflow filename.")
            elif key in {"limit", "page"}:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{key} must be an integer.")
                if key == "limit" and not 1 <= value <= 100:
                    raise ValueError("limit must be between 1 and 100.")
                if key == "page" and not 1 <= value <= 10000:
                    raise ValueError("page must be between 1 and 10000.")
                values[key] = value
            elif key in {"labels", "assignees"}:
                if not isinstance(value, list) or any(
                    not isinstance(item, str) or not item.strip() for item in value
                ):
                    raise ValueError(f"{key} must be an array of non-empty strings.")
                values[key] = value
            elif key in {"inputs", "comments"}:
                if not isinstance(value, (dict, list)):
                    raise ValueError(f"{key} must be an object or array.")
                values[key] = value
            elif key in {"draft", "prerelease", "maintainer_can_modify", "recursive"}:
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be a boolean.")
                values[key] = value
            elif key in {"line", "start_line", "milestone"}:
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{key} must be a positive integer.")
                values[key] = value
            else:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{key} must be a non-empty string.")
                if key in {"branch", "base", "head", "ref"}:
                    value = self._safe_branch(value)
                if key == "path":
                    value = self._safe_file_path(value)
                values[key] = value

        enum_values = {
            "direction": {"asc", "desc"},
            "merge_method": {"merge", "squash", "rebase"},
            "event": {"COMMENT", "APPROVE", "REQUEST_CHANGES"},
            "side": {"LEFT", "RIGHT"},
            "start_side": {"LEFT", "RIGHT"},
            "affiliation": {"outside", "direct", "all"},
            "permission": {"pull", "triage", "push", "maintain", "admin"},
        }
        for key, allowed_values in enum_values.items():
            if key in values and values[key] not in allowed_values:
                raise ValueError(f"{key} must be one of: {', '.join(sorted(allowed_values))}.")

        # The same field name has operation-specific accepted states in GitHub.
        state_values = {
            "list_milestones": {"open", "closed", "all"},
            "create_milestone": {"open", "closed"},
            "list_pull_requests": {"open", "closed", "all"},
            "update_pull_request": {"open", "closed"},
            "update_issue": {"open", "closed"},
            "list_dependabot_alerts": {"open", "dismissed", "fixed", "auto_dismissed"},
            "list_code_scanning_alerts": {"open", "dismissed", "fixed"},
            "list_secret_scanning_alerts": {"open", "resolved"},
        }
        allowed_states = state_values.get(operation)
        if "state" in values and allowed_states is not None and values["state"] not in allowed_states:
            raise ValueError(
                f"state for {operation} must be one of: {', '.join(sorted(allowed_states))}."
            )
        if operation == "update_issue" and "state_reason" in values:
            allowed_reasons = {"completed", "not_planned", "reopened"}
            if values["state_reason"] not in allowed_reasons:
                raise ValueError(
                    "state_reason must be one of: " + ", ".join(sorted(allowed_reasons)) + "."
                )

        encoded = {}
        for key in spec.get("path_fields", ()):
            value = values[key]
            if key == "repo":
                encoded[key] = value
            elif key in {"branch", "base", "head", "ref"}:
                encoded[key] = urllib.parse.quote(self._safe_branch(value), safe="")
            elif key in {"path"}:
                encoded[key] = urllib.parse.quote(self._safe_file_path(value), safe="/")
            else:
                encoded[key] = urllib.parse.quote(str(value), safe="")
        path = spec["path"].format(**encoded)

        query = {}
        for argument, parameter in spec.get("query_fields", {}).items():
            if argument not in values:
                continue
            # GitHub's tree endpoint treats the presence of recursive as true,
            # regardless of its textual value. Omit it to request a shallow tree.
            if argument == "recursive" and values[argument] is False:
                continue
            query[parameter] = (
                min(values[argument], 100) if argument == "limit"
                else str(values[argument]).lower() if argument == "recursive"
                else values[argument]
            )
        payload = {
            field: values[field]
            for field in spec.get("payload_fields", ())
            if field in values
        }
        result = self.request(
            spec["method"], path,
            payload=payload or None,
            query=query or None,
        )
        return result

    def create_file(self, repo, path, content, message, branch):
        """Create a new file only; reject accidental replacement."""
        safe_repo = self._repo(repo)
        path = self._safe_file_path(path)
        branch = self._safe_branch(branch)
        endpoint = f"/repos/{safe_repo}/contents/{urllib.parse.quote(path, safe='/')}"
        try:
            self.request("GET", endpoint, query={"ref": branch})
        except GitHubAPIError as exc:
            if exc.status_code != 404:
                raise
        else:
            raise GitHubAPIError("File already exists; use update_file with its current blob SHA.")
        payload = {
            "message": str(message)[:256],
            "content": base64.b64encode(str(content).encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        return self.request("PUT", endpoint, payload=payload)

    def delete_file(self, repo, path, message, branch, expected_sha):
        """Delete a file only when its current blob SHA matches the caller's read."""
        safe_repo = self._repo(repo)
        path = self._safe_file_path(path)
        branch = self._safe_branch(branch)
        if not isinstance(expected_sha, str) or not expected_sha.strip():
            raise ValueError("expected_sha is required to delete a file.")
        endpoint = f"/repos/{safe_repo}/contents/{urllib.parse.quote(path, safe='/')}"
        current = self.request("GET", endpoint, query={"ref": branch})
        if not isinstance(current, dict) or current.get("sha") != expected_sha:
            raise GitHubAPIError("The remote file changed after it was read; refusing deletion.")
        return self.request("DELETE", endpoint, payload={
            "message": str(message)[:256], "sha": expected_sha, "branch": branch,
        })

    def get_commit(self, repo, commit_sha):
        """Read commit metadata for independent author and commit verification."""
        safe_repo = self._repo(repo)
        if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit_sha):
            raise ValueError("commit_sha must be a valid Git commit SHA.")
        return self.request("GET", f"/repos/{safe_repo}/commits/{commit_sha}")

    def put_file(self, repo, path, content, message, branch, expected_sha=None):
        """Create or update a file; expected_sha prevents overwriting a stale version."""
        safe_repo = self._repo(repo)
        path = self._safe_file_path(path)
        branch = self._safe_branch(branch)
        if not isinstance(content, str):
            raise ValueError("content must be a string.")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message is required.")
        if expected_sha is not None and (
            not isinstance(expected_sha, str) or not expected_sha.strip()
        ):
            raise ValueError("expected_sha must be a non-empty blob SHA when provided.")

        encoded_path = urllib.parse.quote(path, safe="/")
        endpoint = f"/repos/{safe_repo}/contents/{encoded_path}"
        existing = None
        try:
            existing = self.request("GET", endpoint, query={"ref": branch})
        except GitHubAPIError as exc:
            if exc.status_code != 404:
                raise

        current_sha = existing.get("sha") if isinstance(existing, dict) else None
        if expected_sha is not None and current_sha != expected_sha:
            raise GitHubAPIError(
                "The remote file changed after it was read; refusing a stale update."
            )

        payload = {
            "message": message[:256],
            "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        if isinstance(current_sha, str):
            payload["sha"] = current_sha
        return self.request("PUT", endpoint, payload=payload)
