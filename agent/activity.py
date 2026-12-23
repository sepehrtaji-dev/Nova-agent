"""Human-readable activity labels for Nova's live status line.

While Nova works, the desktop UI shows a tiny status chip ("Searching the
web…", "Reading the file…", "Writing…") so the user can always tell what
the model is doing. Tool execution publishes ``ACTIVITY:<phrase>`` events
through the regular status channel; the UI strips the prefix and renders
the phrase, the TUI does the same for its activity trace.
"""
from __future__ import annotations

import json
import re
import uuid
from urllib.parse import urlsplit

# Exact matches for every tool in the registry manifest (config/tools.json).
TOOL_ACTIVITIES = {
    "web_search": "Searching the web",
    "web_fetch": "Reading a webpage",
    "read_file": "Reading the file",
    "write_file": "Writing the file",
    "edit_file": "Editing the file",
    "find_files": "Finding files",
    "list_files": "Listing files",
    "terminal": "Running the command",
    "git": "Working with git",
    "github": "Asking GitHub",
    "noviqx_github_get_repository": "Reading repository details",
    "noviqx_github_list_issues": "Listing GitHub issues",
    "noviqx_github_get_pull_request": "Reading pull request",
    "noviqx_github_list_workflow_runs": "Checking GitHub Actions",
    "noviqx_github_create_branch": "Creating GitHub branch",
    "noviqx_github_create_issue": "Creating GitHub issue",
    "noviqx_github_create_pull_request": "Creating pull request",
    "noviqx_github_get_file": "Reading from GitHub",
    "noviqx_github_update_file": "Updating GitHub file",
    "get_me": "Reading GitHub App identity",
    "desktop": "Controlling the desktop",
    "spawn_subagent": "Delegating to a subagent",
    "update_plan": "Updating the task list",
}

# Keep the manifest coverage map complete for diagnostics and UI tests. The
# request-specific labels below still provide more precise live descriptions.
for _operation in (
    "search_repositories", "search_code", "list_branches", "get_branch", "list_commits", "get_commit", "list_tags",
    "compare_commits", "get_tree", "get_issue", "update_issue",
    "list_issue_comments", "create_issue_comment", "add_issue_labels",
    "add_issue_assignees", "list_labels", "list_milestones", "create_milestone",
    "list_pull_requests", "list_pull_request_files", "list_pull_request_commits",
    "list_pull_request_reviews", "list_pull_request_review_comments",
    "submit_pull_request_review", "create_pull_request_review_comment",
    "update_pull_request", "merge_pull_request", "list_workflows", "get_workflow",
    "get_workflow_run", "list_workflow_jobs", "rerun_workflow",
    "cancel_workflow_run", "dispatch_workflow", "list_check_runs_for_ref", "list_commit_statuses",
    "get_commit_combined_status", "list_workflow_run_artifacts", "list_releases",
    "get_latest_release", "create_release", "list_dependabot_alerts",
    "list_code_scanning_alerts", "list_secret_scanning_alerts",
    "list_repository_collaborators", "create_file", "delete_file",
):
    TOOL_ACTIVITIES.setdefault(
        "noviqx_github_" + _operation, "Working with GitHub"
    )

# Fallback prefixes for tools registered outside the manifest default set
# (custom registries, plugins) whose names still hint at their purpose.
PREFIX_ACTIVITIES = (
    ("web_search", "Searching the web"),
    ("github", "Asking GitHub"),
    ("git_", "Working with git"),
    ("web_", "Searching the web"),
    ("file", "Working with files"),
)

ACTIVITY_PREFIX = "ACTIVITY:"
ACTIVITY_EVENT_PREFIX = "AGENT_ACTIVITY:"

# Shared phase labels: every loop waits on the model (thinking) before the
# final answer streams out (writing). Tool calls publish their own phrases.
THINKING_ACTIVITY = ACTIVITY_PREFIX + "Thinking"
WRITING_ACTIVITY = ACTIVITY_PREFIX + "Writing"


def format_activity(name):
    """Return the legacy ``ACTIVITY:<phrase>`` status event."""
    return ACTIVITY_PREFIX + activity_for(name)


def activity_for(name, arguments=None):
    """Return a concise, user-facing label for a real tool invocation."""
    if not isinstance(name, str) or not name.strip():
        return "Working"
    name = name.strip()
    args = arguments if isinstance(arguments, dict) else {}
    lowered = name.casefold()

    if lowered == "web_search":
        query = str(args.get("query") or "")
        for site, label in (
            ("curseforge", "CurseForge"),
            ("modrinth", "Modrinth"),
            ("github", "GitHub"),
            ("planetminecraft", "Planet Minecraft"),
        ):
            if site in query.casefold():
                return f"Searching {label}"
        return "Searching the web"
    if lowered == "web_fetch":
        url = str(args.get("url") or "")
        try:
            host = (urlsplit(url).hostname or "").removeprefix("www.")
        except ValueError:
            host = ""
        return f"Reading {host}" if host else "Reading a webpage"
    if lowered == "write_file":
        return "Writing file"
    if lowered == "get_me":
        return "Reading GitHub App identity"
    if lowered.startswith("noviqx_github_"):
        action = lowered.removeprefix("noviqx_github_")
        labels = {
            "search_repositories": "Searching GitHub repositories",
            "search_code": "Searching GitHub code",
            "list_branches": "Listing GitHub branches",
            "get_branch": "Reading GitHub branch",
            "list_commits": "Inspecting commit history",
            "get_commit": "Reading Git commit",
            "list_tags": "Listing Git tags",
            "compare_commits": "Comparing Git revisions",
            "get_tree": "Inspecting repository tree",
            "get_issue": "Reading GitHub issue",
            "update_issue": "Updating GitHub issue",
            "list_issue_comments": "Reading issue discussion",
            "create_issue_comment": "Posting issue comment",
            "add_issue_labels": "Applying issue labels",
            "add_issue_assignees": "Assigning GitHub issue",
            "list_labels": "Listing repository labels",
            "list_milestones": "Listing milestones",
            "create_milestone": "Creating milestone",
            "list_pull_requests": "Listing pull requests",
            "list_pull_request_files": "Inspecting pull request files",
            "list_pull_request_commits": "Inspecting pull request commits",
            "list_pull_request_reviews": "Reading pull request reviews",
            "list_pull_request_review_comments": "Reading code review comments",
            "submit_pull_request_review": "Submitting pull request review",
            "create_pull_request_review_comment": "Commenting on code diff",
            "update_pull_request": "Updating pull request",
            "merge_pull_request": "Merging pull request",
            "list_workflows": "Listing GitHub workflows",
            "get_workflow": "Reading workflow configuration",
            "get_workflow_run": "Inspecting workflow run",
            "list_workflow_jobs": "Inspecting CI jobs",
            "list_check_runs_for_ref": "Checking commit checks",
            "list_commit_statuses": "Reading commit statuses",
            "get_commit_combined_status": "Checking commit status",
            "list_workflow_run_artifacts": "Listing CI artifacts",
            "rerun_workflow": "Rerunning GitHub Actions",
            "cancel_workflow_run": "Cancelling workflow run",
            "dispatch_workflow": "Dispatching GitHub workflow",
            "list_releases": "Listing GitHub releases",
            "get_latest_release": "Reading latest release",
            "create_release": "Creating GitHub release",
            "list_dependabot_alerts": "Checking Dependabot alerts",
            "list_code_scanning_alerts": "Checking code scanning alerts",
            "list_secret_scanning_alerts": "Checking secret scanning alerts",
            "list_repository_collaborators": "Checking repository collaborators",
            "create_file": "Creating GitHub file",
            "delete_file": "Deleting GitHub file",
        }
        if action in labels:
            return labels[action]

    exact = TOOL_ACTIVITIES.get(name)
    if exact:
        return exact
    for prefix, phrase in PREFIX_ACTIVITIES:
        if lowered.startswith(prefix):
            return phrase
    return f"Using {name}"


def activity_detail(name, arguments=None):
    """Expose only safe, short context; never forward arbitrary tool arguments."""
    args = arguments if isinstance(arguments, dict) else {}
    lowered = str(name or "").casefold()
    if lowered == "web_search":
        query = " ".join(str(args.get("query") or "").split())
        return query[:100]
    if lowered == "noviqx_github_search_code":
        return " ".join(str(args.get("query") or "").split())[:100]
    if lowered == "web_fetch":
        try:
            parsed = urlsplit(str(args.get("url") or ""))
            return (parsed.hostname or "")[:100]
        except ValueError:
            return ""
    if lowered in {"read_file", "write_file", "edit_file", "noviqx_github_get_file",
                   "noviqx_github_update_file"}:
        path = str(args.get("path") or "")
        repo = str(args.get("repo") or "")
        detail = f"{repo}/{path}" if repo else path
        return detail[:120]
    if lowered.startswith("noviqx_github_"):
        repo = str(args.get("repo") or "")
        if "number" in args:
            return f"{repo} #{args.get('number')}"[:120]
        if "branch" in args:
            return f"{repo} · {args.get('branch')}"[:120]
        if "title" in args:
            return f"{repo} · {args.get('title')}"[:120]
        return repo[:120]
    if lowered == "get_me":
        return "GitHub App installation identity"
    return ""


def format_activity_event(name, state, call_id, arguments=None, verification=None,
                          evidence=None, diff=None):
    """Serialize a tool lifecycle event without exposing raw arguments or secrets."""
    payload = {
        "kind": "tool",
        "id": str(call_id or uuid.uuid4().hex),
        "tool": str(name or "tool"),
        "label": activity_for(name, arguments),
        "state": str(state or "running"),
    }
    detail = activity_detail(name, arguments)
    if detail:
        payload["detail"] = detail
    if verification:
        payload["verification"] = str(verification)[:40]
    if evidence:
        payload["evidence"] = str(evidence)[:400]
    if diff:
        payload["diff"] = str(diff)[:1200]
    return ACTIVITY_EVENT_PREFIX + json.dumps(payload, ensure_ascii=False)


def format_phase_event(label, event_id=None):
    """Serialize an observable agent phase, not private model deliberation."""
    payload = {
        "kind": "phase",
        "id": str(event_id or ("phase-" + uuid.uuid4().hex)),
        "label": str(label or "Working")[:80],
        "state": "running",
    }
    return ACTIVITY_EVENT_PREFIX + json.dumps(payload, ensure_ascii=False)
