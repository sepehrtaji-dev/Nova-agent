"""Registry-driven tool awareness.

Everything here is derived from the live tool registry. No tool name, count, or
capability is hardcoded: adding, removing, renaming, or disabling a tool in
config/tools.json changes what the model is told, automatically.

This exists because the model previously described its own tools incorrectly
(claiming it had no way to read a file while read_file was enabled). The fix is
to render the registry into the prompt on every generation rather than relying
on the model's memory of a list it saw once.
"""
from __future__ import annotations

import inspect
import re


def _field(metadata, key, default=None):
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return getattr(metadata, key, default)


def _schema_summary(metadata):
    """Human-readable argument summary derived from the declared JSON schema."""
    schema = _field(metadata, "input_schema")
    if not isinstance(schema, dict):
        return ""

    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return ""

    required = schema.get("required")
    required_names = set(required) if isinstance(required, list) else set()

    parts = []
    for name, definition in properties.items():
        definition = definition if isinstance(definition, dict) else {}
        if definition.get("x-generated") is True:
            continue
        kind = definition.get("type", "any")
        allowed = definition.get("enum")
        if isinstance(allowed, list) and allowed:
            shown = "|".join(str(item) for item in allowed[:6])
            kind = f"{kind}: {shown}"
        marker = "" if name in required_names else "?"
        parts.append(f"{name}{marker}:{kind}")
    return ", ".join(parts)


def tool_entries(core, allowed_tools=None):
    """Live tool records for the current core instance, sorted by name."""
    registry = getattr(getattr(core, "tools", None), "tools", None)
    if not isinstance(registry, dict):
        return []

    access = getattr(core, "access", None)
    access = access if isinstance(access, dict) else {}

    allowed_set = set(allowed_tools) if allowed_tools is not None else None
    entries = []
    for name, raw in sorted(registry.items(), key=lambda item: str(item[0])):
        if allowed_set is not None and name not in allowed_set:
            continue
        metadata = raw if isinstance(raw, dict) else {}
        capability = _field(metadata, "capability")
        # A tool is usable only when its capability is switched on. A tool with
        # no declared capability is always usable, matching _allowed_tools().
        enabled = bool(access.get(capability, False)) if capability else True
        entries.append({
            "name": str(name),
            "description": str(_field(metadata, "description", "") or "").strip(),
            "capability": str(capability) if capability else "",
            "enabled": enabled,
            "arguments": _schema_summary(metadata),
            "returns": _returns_summary(metadata),
        })
    return entries


def _returns_summary(metadata):
    """First line of the handler's own docstring, if it documents its output."""
    function = _field(metadata, "function")
    if not callable(function):
        return ""
    doc = inspect.getdoc(function)
    if not doc:
        return ""
    first = doc.strip().splitlines()[0].strip()
    return first if first.lower().startswith(("input", "returns", "output")) else ""


def render_tools(core, include_disabled=True, allowed_tools=None):
    """Registry-derived tool listing for prompts. Never hardcodes tool names."""
    entries = tool_entries(core, allowed_tools=allowed_tools)
    if not entries:
        return "No tools are registered or available for this request."

    enabled = [entry for entry in entries if entry["enabled"]]
    disabled = [entry for entry in entries if not entry["enabled"]]

    lines = []
    if enabled:
        lines.append("TOOLS YOU CAN USE RIGHT NOW:")
        for entry in enabled:
            line = f"- {entry['name']}"
            if entry["arguments"]:
                line += f"({entry['arguments']})"
            if entry["description"]:
                line += f": {entry['description']}"
            lines.append(line)
    else:
        lines.append("TOOLS YOU CAN USE RIGHT NOW: none. No tool is currently "
                     "enabled, so do not claim you can perform tool actions.")

    if include_disabled and disabled:
        lines.append("")
        lines.append("REGISTERED BUT DISABLED BY PERMISSION (you cannot use "
                     "these until enabled):")
        for entry in disabled:
            line = f"- {entry['name']}"
            if entry["capability"]:
                line += f" (capability: {entry['capability']})"
            lines.append(line)

    return "\n".join(lines)


def render_memory(core, allowed_tools=None):
    """Compact tool facts the model should carry into every turn."""
    entries = tool_entries(core, allowed_tools=allowed_tools)
    if not entries:
        return "No tools are available for this request."

    enabled_names = [entry["name"] for entry in entries if entry["enabled"]]
    disabled_names = [entry["name"] for entry in entries if not entry["enabled"]]

    lines = [
        f"You currently have {len(enabled_names)} usable tool(s): "
        f"{', '.join(enabled_names) if enabled_names else 'none'}.",
    ]
    if disabled_names:
        lines.append(
            "These tools exist but are switched off by permission, so you cannot "
            f"call them: {', '.join(disabled_names)}."
        )
    lines.append(
        "This list is generated live from the running registry. Trust it over "
        "any assumption: never say you lack a tool that appears above, and "
        "never claim a tool that is absent or disabled."
    )
    return " ".join(lines)


def render_workspace(core):
    """Describe the real workspace roots so paths are never guessed.

    The model otherwise invents a plausible absolute path (the source tree it
    was told about) and passes location='system', writing outside the intended
    workspace. Printing the resolved roots removes the guesswork.
    """
    lines = []
    try:
        import os

        root = os.path.abspath(os.getcwd())
        lines.append(f"Current working directory: {root}")
        lines.append(f"Default projects folder: {os.path.join(root, 'projects')}")
        lines.append(
            "When a task refers to 'the projects folder' or 'the workspace', use "
            "location='projects' with a path relative to that folder "
            "(for example path='todo.txt'). Do not build an absolute path "
            "yourself and do not use location='system' unless the user gave you "
            "an absolute path outside the workspace."
        )
    except Exception:
        return "Workspace roots are unavailable."
    return "\n".join(lines)


def render_platform():
    """Tell the model which shell utilities exist, so it stops guessing POSIX ones."""
    import os

    if os.name == "nt":
        return (
            "Operating system: Windows. There is no touch, grep, cat, ls, rm, "
            "cp, mv, sed, or awk. Prefer the file tools over shell commands for "
            "creating, reading, and listing files. If you must run a program, "
            "use one that exists on Windows (python, git, pip, dir is a shell "
            "builtin and cannot be run directly)."
        )
    return (
        "Operating system: POSIX. Standard shell utilities may exist, but prefer "
        "the file tools for creating, reading, and listing files."
    )


def render_for_prompt(core, allowed_tools=None):
    """Full tool awareness block for prompts: listing plus memory statement."""
    return (
        render_tools(core, allowed_tools=allowed_tools)
        + "\n\n"
        + render_memory(core, allowed_tools=allowed_tools)
        + "\n\n"
        + render_workspace(core)
        + "\n\n"
        + render_platform()
    )


def select_tools_for_request(core, message, allowed_tools, conversation_history=None):
    """Expose the relevant GitHub tools without advertising unrelated writes.

    All tools remain registered. This request-scoped view keeps small-model
    context manageable and withholds high-impact actions unless requested.
    """
    allowed = set(allowed_tools or ())
    github_names = {
        name for name in allowed
        if name == "get_me" or name.startswith("noviqx_github_")
    }
    text = " ".join(str(message or "").casefold().split())
    github_request = bool(re.search(
        r"\b(?:github|noviqx|pull requests?|prs?|issues?)\b",
        text,
    )) or bool(
        re.search(r"\b(?:repo|repository)\b", text)
        and re.search(
            r"\b(?:create|update|edit|modify|overwrite|replace)\b[^.!?\n]{0,50}\b(?:file|branch)\b"
            r"|\b(?:create|make|open)\b[^.!?\n]{0,40}\bbranch\b",
            text,
        )
    )

    # Only inherit GitHub scope for an affirmative reply to an explicit
    # confirmation question about the immediately preceding GitHub request.
    history = conversation_history if isinstance(conversation_history, list) else []
    recent = [
        item for item in history[-4:]
        if isinstance(item, dict)
        and str(item.get("role", "")).lower() in {"user", "assistant"}
    ]
    acknowledgement = " ".join(re.sub(r"[,!?]+", " ", text).split())
    current_is_ack = bool(re.fullmatch(
        r"(?:yes|yeah|yep|sure|okay|ok|go ahead|yes go ahead|yeah go ahead|"
        r"sure go ahead|proceed|do it|please do|yes please|continue|"
        r"go on|sounds good)",
        acknowledgement,
    ))
    if not github_request and current_is_ack and len(recent) >= 2:
        # Bind the confirmation to the immediately preceding user request.
        # Independently selecting the latest user and assistant messages can
        # combine unrelated turns and revive stale GitHub scope.
        previous_item = recent[-1]
        request_item = recent[-2]
        if (
            str(previous_item.get("role", "")).lower() == "assistant"
            and str(request_item.get("role", "")).lower() == "user"
        ):
            previous_assistant = str(previous_item.get("content", "")).casefold()
            previous_user = str(request_item.get("content", "")).casefold()
            asked_confirmation = bool(re.search(
                r"\b(?:should i|would you like me to|want me to|shall i|"
                r"do you want me to|say yes|confirm|go ahead|proceed)\b",
                previous_assistant,
            ))
            prior_github = bool(re.search(
                r"\b(?:github|noviqx|repository|repositories|repo|pull requests?|prs?|issues?)\b",
                previous_user,
            ))
            github_request = asked_confirmation and prior_github
            if github_request:
                # Re-evaluate the pending user request, not the assistant's
                # confirmation wording or the short acknowledgement.
                text = previous_user

    from agent.intent_policy import should_use_tools
    if not should_use_tools(text):
        return set()

    # Build a small request-scoped tool surface. Claude Code benefits from
    # model-native tool training; local models generally perform better when
    # unrelated web, desktop, terminal, and repository tools are not competing
    # for attention on every turn.
    selected = set()
    registry = getattr(getattr(core, "tools", None), "tools", {})
    registry = registry if isinstance(registry, dict) else {}

    def add_if_allowed(name):
        """Never let request matching grant a capability the session lacks."""
        if name in allowed:
            selected.add(name)

    def add_capability(capability, exclude=()):
        excluded = set(exclude)
        for name, metadata in registry.items():
            if name in allowed and name not in excluded and isinstance(metadata, dict):
                if metadata.get("capability") == capability:
                    selected.add(name)

    web_request = bool(re.search(
        r"\b(?:web|internet|online|news|sources?|citations?|research|look\s+up|look\s+for|search|google|browse|find\s+out)\b",
        text,
    )) or any(phrase in text for phrase in (
        "سرچ", "جستجو", "جست‌وجو", "توی اینترنت", "در اینترنت", "در وب",
        "آنلاین", "تحقیق کن", "خبرهای جدید",
    ))
    project_request = bool(re.search(
        r"\b(?:file|folder|project|repo|repository|code|codebase|script|app|program|"
        r"test|terminal|command|workspace|calculator|todo|to-do)\b",
        text,
    )) or any(phrase in text for phrase in (
        "فایل", "پوشه", "پروژه", "کد", "برنامه", "اسکریپت", "ترمینال",
        "دسکتاپ", "ماشین حساب", "تودو",
    ))
    explicit_write = bool(re.search(
        r"\b(?:create|build|implement|make|write|generate|edit|update|"
        r"modify|fix|debug|repair|save|export)\b",
        text,
    )) or any(phrase in text for phrase in (
        "بساز", "ایجاد کن", "درست کن", "بنویس", "ویرایش کن", "تغییر بده",
        "اصلاح کن", "فیکس کن", "رفع کن", "برطرف کن", "ذخیره کن",
    ))
    terminal_request = bool(re.search(
        r"\b(?:run|execute|test|build|compile|install|terminal|command|"
        r"pytest|unittest|lint|typecheck)\b",
        text,
    )) or any(phrase in text for phrase in (
        "اجرا کن", "ران کن", "تست کن", "کامپایل کن", "نصب کن",
        "ترمینال", "دستور",
    ))
    desktop_target_match = re.search(
        r"\b(?:open|launch|focus|start|switch\s+to)\s+"
        r"(?:(?:the|a|an|my)\s+)?[a-z0-9][\w.+#-]*(?:\s+[a-z0-9][\w.+#-]*){0,2}\b",
        text,
    )
    explicit_desktop_target = bool(desktop_target_match)
    non_app_target = bool(
        desktop_target_match
        and (
            re.search(
                r"\b(?:file|folder|project|repo|repository|document|terminal|command|"
                r"script|website|webpage|url|link|chat|conversation|settings)\b",
                desktop_target_match.group(0),
            )
            or re.search(r"\.[a-z0-9]{1,8}\b", desktop_target_match.group(0))
            or (
                re.search(r"\bcode\b", desktop_target_match.group(0))
                and not re.search(r"\b(?:vs|visual\s+studio)\s+code\b", desktop_target_match.group(0))
            )
        )
    )
    desktop_request = bool(re.search(
        r"\b(?:desktop|open|launch|focus)\b[^.!?\n]{0,40}"
        r"\b(?:app|application|window|program)\b",
        text,
    )) or (explicit_desktop_target and not non_app_target) or (
        "دسکتاپ" in text
        and any(phrase in text for phrase in (
            "باز کن", "اجرا کن", "کنترل کن", "کلیک کن", "روی دسکتاپ",
            "پنجره", "برنامه",
        ))
    )
    # A recognized application target such as "VS Code" contains the word
    # "code", but that does not make the request a project/code task. Keep
    # app-launch requests scoped to desktop control unless the target is a
    # file, project, script, or other explicitly non-app resource.
    if explicit_desktop_target and not non_app_target:
        project_request = False
    git_request = bool(re.search(
        r"\b(?:git|commit|push|pull|branch|merge|rebase|stash|"
        r"repository|repo)\b",
        text,
    ))
    explicit_web_scope = bool(re.search(r"\b(?:web|internet|online)\b", text)) or any(
        phrase in text for phrase in ("اینترنت", "وب", "آنلاین")
    )
    if (github_request or project_request or git_request) and not explicit_web_scope:
        # "Search this repo" and "search GitHub" are local/repository searches,
        # not requests to browse the public web.
        if re.search(r"\bsearch\b", text) or any(
            phrase in text for phrase in ("سرچ", "جستجو", "جست‌وجو")
        ):
            web_request = False
    if (
        not web_request
        and not git_request
        and not project_request
        and re.search(r"\b(?:latest|current|currently|today|recent|right now)\b", text)
    ):
        web_request = True

    if web_request:
        add_if_allowed("web_search")
        add_if_allowed("web_fetch")

    if (project_request and not github_request) or (
        not web_request and not github_request and not git_request and not desktop_request
    ):
        for name in ("read_file", "find_files", "list_files"):
            add_if_allowed(name)
        if explicit_write:
            add_if_allowed("write_file")
            add_if_allowed("edit_file")
        if terminal_request or re.search(r"\b(?:code|app|script|program|bug|test)\b", text):
            add_if_allowed("terminal")
        if re.search(r"\b(?:then|after that|end[- ]to[- ]end|multi[- ]step|"
                     r"several files|multiple files|full project)\b", text):
            add_if_allowed("update_plan")
        if re.search(r"\b(?:delegate|subagent|sub-agent)\b", text):
            add_if_allowed("spawn_subagent")

    if desktop_request:
        add_if_allowed("desktop")

    if git_request:
        add_capability("git", exclude=github_names)

    if not github_request:
        return selected

    # Generic repository/issue mentions may expose read-only discovery tools,
    # never file mutation or branch creation.
    base = {
        "get_repository", "search_repositories", "search_code", "list_branches", "get_branch",
        "list_commits", "get_commit", "list_tags", "compare_commits", "get_tree",
        "get_file",
    }
    selected |= {f"noviqx_github_{name}" for name in base} & github_names

    if re.search(r"\b(?:create|add|write|upload)\b[^.!?\n]{0,40}\bfile\b|\bnew file\b", text):
        add_if_allowed("noviqx_github_create_file")
    if re.search(r"\b(?:update|edit|modify|overwrite|replace)\b[^.!?\n]{0,40}\bfile\b", text):
        add_if_allowed("noviqx_github_update_file")
    if re.search(r"\b(?:create|make|open)\b[^.!?\n]{0,40}\bbranch\b|\bnew branch\b", text):
        add_if_allowed("noviqx_github_create_branch")

    if re.search(r"\b(?:account|connected|installation|identity|who am i|permissions)\b", text):
        add_if_allowed("get_me")

    if re.search(r"\b(?:issue|issues|ticket|label|labels|milestone|assignee|comment)\b", text):
        group = {"list_issues", "get_issue", "list_issue_comments", "list_labels", "list_milestones"}
        selected |= {f"noviqx_github_{name}" for name in group} & github_names
        if re.search(r"\b(?:create|open|file|raise)\b[^.!?\n]{0,40}\b(?:issue|ticket)\b", text):
            add_if_allowed("noviqx_github_create_issue")
        if re.search(r"\b(?:update|edit|close|reopen|assign|label)\b", text):
            selected |= {
                "noviqx_github_update_issue", "noviqx_github_add_issue_labels",
                "noviqx_github_add_issue_assignees",
            } & github_names
        if re.search(r"\b(?:comment|reply|respond)\b", text):
            add_if_allowed("noviqx_github_create_issue_comment")
        if re.search(r"\bcreate\b[^.!?\n]{0,40}\bmilestone\b", text):
            add_if_allowed("noviqx_github_create_milestone")

    if re.search(r"\b(?:pull requests?|prs?|review|diff|merge)\b", text):
        read_group = {
            "get_pull_request", "list_pull_requests", "list_pull_request_files",
            "list_pull_request_commits", "list_pull_request_reviews",
            "list_pull_request_review_comments",
        }
        selected |= {f"noviqx_github_{name}" for name in read_group} & github_names
        if re.search(r"\b(?:create|open|draft)\b[^.!?\n]{0,40}\b(?:pull request|pr)\b", text):
            add_if_allowed("noviqx_github_create_pull_request")
        if re.search(r"\b(?:update|edit|retarget)\b[^.!?\n]{0,40}\b(?:pull request|pr)\b", text):
            add_if_allowed("noviqx_github_update_pull_request")
        if re.search(r"\b(?:submit review|approve|request changes|comment on (?:the )?(?:pull request|pr))\b", text):
            selected |= {
                "noviqx_github_submit_pull_request_review",
                "noviqx_github_create_pull_request_review_comment",
            } & github_names
        # A mention of "merge" is not an instruction to merge. Require an
        # explicit target and affirmative intent, and reject negated clauses.
        merge_match = re.search(
            r"\b(?:please\s+)?merge\s+(?:(?:the|this|that)\s+)?"
            r"(?:pull request|pr\b|#\d+|it\b|this\b|that\b)",
            text,
        )
        if merge_match:
            clause_start = max(
                text.rfind(".", 0, merge_match.start()),
                text.rfind("!", 0, merge_match.start()),
                text.rfind("?", 0, merge_match.start()),
                text.rfind("\n", 0, merge_match.start()),
            ) + 1
            clause_prefix = text[clause_start:merge_match.start()]
            negated = re.search(
                r"\b(?:don['’]t|do not|never|not|avoid|without|no)\b",
                clause_prefix,
            )
            if not negated:
                add_if_allowed("noviqx_github_merge_pull_request")

    if re.search(r"\b(?:actions|workflow|workflows|ci|pipeline|build|job|jobs|rerun|dispatch|cancel)\b", text):
        read_group = {
            "list_workflow_runs", "list_workflows", "get_workflow",
            "get_workflow_run", "list_workflow_jobs", "list_workflow_run_artifacts",
            "list_check_runs_for_ref", "list_commit_statuses", "get_commit_combined_status",
        }
        selected |= {f"noviqx_github_{name}" for name in read_group} & github_names
        if re.search(r"\brerun\b", text):
            add_if_allowed("noviqx_github_rerun_workflow")
        if re.search(r"\bcancel\b[^.!?\n]{0,40}\b(?:workflow|run|job)\b", text):
            add_if_allowed("noviqx_github_cancel_workflow_run")
        if re.search(r"\bdispatch\b", text):
            add_if_allowed("noviqx_github_dispatch_workflow")

    if re.search(r"\b(?:release|releases|publish|version tag)\b", text):
        selected |= {
            "noviqx_github_list_releases", "noviqx_github_get_latest_release",
        } & github_names
        if re.search(r"\b(?:create|publish)\b[^.!?\n]{0,40}\brelease\b", text):
            add_if_allowed("noviqx_github_create_release")

    if re.search(r"\b(?:security|vulnerabilit|dependabot|secret scanning|code scanning)\b", text):
        group = {
            "list_dependabot_alerts", "list_code_scanning_alerts",
            "list_secret_scanning_alerts",
        }
        selected |= {f"noviqx_github_{name}" for name in group} & github_names

    if re.search(r"\b(?:collaborator|collaborators|team members|access permissions)\b", text):
        add_if_allowed("noviqx_github_list_repository_collaborators")

    if re.search(r"\bdelete\b[^.!?\n]{0,40}\bfile\b", text):
        add_if_allowed("noviqx_github_delete_file")
    return selected
