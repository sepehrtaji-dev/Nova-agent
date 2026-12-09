# NoviqX GitHub App and MCP (local development)

This optional integration is separate from Nova's existing read-only `gh`
CLI tool. It authenticates as the NoviqX GitHub App installation and exposes a
local MCP server over stdio.

## Install

```powershell
python -m pip install -r requirements.txt -r requirements-noviqx.txt
```

## Configure this computer

Set these variables in the shell that launches Nova or the MCP client:

```powershell
$env:NOVIQX_APP_ID = "5667949"
$env:NOVIQX_INSTALLATION_ID = "179860235"
$env:NOVIQX_PRIVATE_KEY_PATH = "$env:USERPROFILE\Documents\noviqx.2026-11-08.private-key.pem"
```

The path is machine-specific configuration, not source code. On another
computer, set `NOVIQX_PRIVATE_KEY_PATH` to that machine's secure key location.
Do not distribute the PEM to other users. For now this is a single-developer
local setup. When a hosted service is introduced, move App-key signing and
installation-token issuance behind that service.

## Test authentication without printing the token

```powershell
python -c "from integrations.noviqx.auth import GitHubAppAuth; t=GitHubAppAuth().get_installation_token(); print('Installation token acquired:', bool(t))"
```

This prints only whether a token was acquired. Never print, log, paste, or
commit the token or PEM contents.

## Run the MCP server

```powershell
python -m integrations.noviqx.mcp_server
```

Configure an MCP client to launch this command from the Nova repository root.
The server uses stdio; do not launch it in shared network mode.

## Nova ToolRegistry integration

Nova registers ten NoviqX-backed tools in `config/tools.json` (the PyJWT dependency is part of the core requirements):

- `get_me`: report the NoviqX GitHub App identity, installation target account or organization, repository-selection mode, and granted permissions. This reports the App installation identity, not the human who configured it.
- `noviqx_github_get_repository`: read repository metadata and its default branch.
- `noviqx_github_list_issues`: list issues only; pull requests are filtered out.
- `noviqx_github_get_pull_request`: read pull-request details.
- `noviqx_github_list_workflow_runs`: inspect recent Actions runs.
- `noviqx_github_create_branch`: create a branch from an existing branch.
- `noviqx_github_create_issue`: create a repository issue.
- `noviqx_github_create_pull_request`: create a draft pull request.
- `noviqx_github_get_file` and `noviqx_github_update_file`: read and safely update repository files.

- `noviqx_github_get_file`: read a remote file and obtain its current blob SHA.
- `noviqx_github_update_file`: update an existing file using that SHA as
  `expected_sha`; stale writes are rejected.

When `/self` reports `configured_not_yet_verified`, the tools are registered, the Git capability is enabled, and the required local App configuration is present; this is not a live connectivity test. The `git` permission switch controls both the existing GitHub CLI tool and NoviqX tools.

These tools use `NoviqXGitHubTools`, which shares the same
`NoviqXGitHub` REST client and GitHub App authentication as the stdio MCP
server. They are registered in Nova's existing ToolRegistry and use its normal
model-selected tool-call loop, capability permissions, and verifier. Nova does
not start a second agent or hardcode a version-bump workflow. The stdio MCP
server remains available to external MCP clients.

## Tools

- Read repository metadata, issues, pull requests, and workflow runs.
- Create branches, issues, and draft pull requests.
- Read a repository file and update it with an expected blob SHA on a selected branch.

Merge, delete, release, workflow-editing, and administration operations are not
exposed. GitHub App permissions and selected installation repositories remain
the upper bound on access.

## Security

- The PEM is read from a local path and is never included in MCP tool arguments.
- Installation tokens are cached in process memory and refreshed before expiry.
- Error messages omit API response bodies and authorization data.
- MCP is local stdio only. Do not expose it to a network until transport
  security, user isolation, and authorization are designed for hosted use.
- GitHub App permissions must include the permissions required by each tool.
