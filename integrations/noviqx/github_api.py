"""Small GitHub REST client authenticated as the NoviqX installation."""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.parse
import urllib.request

from integrations.noviqx.auth import GitHubAppAuth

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
        items = self.request(
            "GET", f"/repos/{self._repo(repo)}/issues",
            query={"state": state, "per_page": max(1, min(int(limit), 50))},
        )
        # GitHub's Issues API intentionally includes pull requests. Keep this
        # method's contract issue-only so callers do not double-count PRs.
        if not isinstance(items, list):
            raise GitHubAPIError("GitHub returned an invalid issues collection.")
        return [
            item for item in items
            if isinstance(item, dict) and "pull_request" not in item
        ]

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
