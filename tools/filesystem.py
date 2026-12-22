"""
Nova FileSystem Tool
────────────────────
Supports three location modes:

  "projects"  → Nova's own projects/ workspace (sandboxed, default)
  "desktop"   → User's Desktop folder
  "system"    → Absolute path anywhere on the system (PC access required)

When location is "system", the path field must be an absolute path.
Example:
    {"path": "/home/user/Documents/notes.txt", "location": "system"}
    {"path": "C:/Users/user/Documents/notes.txt", "location": "system"}

Protected system paths are blocked even in system mode. Note that user home
directories (/home, /root, and their Windows equivalents) are currently blocked
in system mode as well, so the examples below are NOT reachable until that
policy is relaxed.
"""

import os
import ntpath
import json
import stat
import tempfile


class FileSystemTool:

    # ── Paths blocked even in system mode ─────────────────────────────────────
    _BLOCKED_PREFIXES = [
        "/proc",
        "/sys",
        "/dev",
        "/boot",
        "/etc/shadow",
        "/etc/sudoers",
        "/etc/passwd",
        "/etc/hosts",
        "/home",
        "/root",
        "/var/log",
    ]

    _BLOCKED_SUBSTRINGS = [
        ".ssh",
        ".bashrc",
        ".profile",
        ".gitconfig",
    ]

    _BLOCKED_EXTENSIONS = {
        ".so", ".dll", ".sys", ".ko",  # shared libs / kernel modules
    }

    def __init__(self):
        self.base_path    = os.path.abspath(os.getcwd())
        self.projects_path = os.path.join(self.base_path, "projects")
        self.desktop_path  = os.path.join(os.path.expanduser("~"), "Desktop")
        os.makedirs(self.projects_path, exist_ok=True)

    def _atomic_write_text(self, full_path, content, encoding="utf-8"):
        """Replace a text file atomically, preserving existing permission bits."""
        parent = os.path.dirname(full_path) or os.curdir
        os.makedirs(parent, exist_ok=True)

        existing_mode = None
        try:
            existing_mode = stat.S_IMODE(os.stat(full_path).st_mode)
        except FileNotFoundError:
            pass

        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".nova-write-",
            suffix=".tmp",
            dir=parent,
        )
        try:
            with os.fdopen(descriptor, "w", encoding=encoding, newline="") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())

            if existing_mode is not None:
                os.chmod(temporary_path, existing_mode)

            os.replace(temporary_path, full_path)
        except Exception:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            raise

    # ── Path resolution ───────────────────────────────────────────────────────

    def _resolve_path(self, path, location="projects"):
        path     = str(path).strip()
        location = str(location or "projects").lower().strip()

        if not path:
            raise ValueError("Path cannot be empty.")

        if location == "system":
            # Must be absolute
            if not os.path.isabs(path):
                raise ValueError(
                    f"System location requires an absolute path. Got: {path!r}\n"
                    "Example: /home/user/file.txt  or  C:/Users/user/file.txt"
                )
            full_path = os.path.abspath(path)
            self._check_system_path(full_path)
            return full_path

        if location == "desktop":
            root = os.path.abspath(self.desktop_path)
        elif location == "projects":
            root = os.path.abspath(self.projects_path)
        else:
            raise ValueError(
                f"Invalid location: {location!r}. "
                "Use 'projects', 'desktop', or 'system'."
            )

        # Relative path — resolve real paths too, so symlinks cannot escape
        # the selected workspace root.
        root = os.path.realpath(root)
        full_path = os.path.abspath(os.path.join(root, path))
        candidate_real = os.path.realpath(full_path)

        def _inside(candidate):
            """True when candidate is the root itself or a descendant of it."""
            try:
                return os.path.commonpath([root, candidate]) == root
            except ValueError:
                # Different drives on Windows can never be common.
                return False

        # Checking the parent directory by realpath catches a symlinked parent
        # that redirects outside the workspace. When the path IS the root,
        # dirname() yields the root's parent, which is legitimately outside, so
        # only apply the parent check to strict descendants.
        parent_real = os.path.realpath(os.path.dirname(full_path))
        escapes_parent = full_path != root and not _inside(parent_real)

        if escapes_parent or not _inside(candidate_real):
            raise ValueError(
                f"Path escapes workspace root. "
                f"Root: {root}  Path: {full_path}"
            )

        return full_path

    def _check_system_path(self, full_path):
        """Block protected targets after canonicalizing symlinks and path case.

        Blocked prefixes are written in POSIX form, but on Windows
        os.path.abspath("/etc/shadow") becomes "C:\\etc\\shadow", which never
        matches the literal "/etc/shadow" entry. Both the candidate and the
        blocklist entry are therefore normalized to a single POSIX-ish form,
        with any drive letter and leading separators stripped, so the same
        rules apply on every platform.
        """

        def normalize(value):
            text = str(value).replace("\\", "/")
            # Drop a Windows drive prefix ("C:/...") and UNC share markers.
            if len(text) > 1 and text[1] == ":":
                text = text[2:]
            text = text.lstrip("/")
            # Collapse duplicate separators so "//etc//shadow" matches.
            while "//" in text:
                text = text.replace("//", "/")
            return text.rstrip("/").casefold()

        # Check the requested path and its resolved target: a harmless-looking
        # symlink must not redirect a read/write into a protected system file.
        raw_path = str(full_path)

        # A Windows drive path is absolute in Windows syntax, but POSIX
        # os.path.abspath() treats it as a relative filename. On Linux CI,
        # e.g. "C:/projects/nova/main.py" can therefore become
        # "/home/runner/work/.../C:/projects/nova/main.py" and falsely match
        # the protected "/home" prefix. Do not resolve a foreign drive path
        # against the host's current working directory. Its raw, normalized
        # form is still checked against the cross-platform blocklist below.
        foreign_windows_drive = (
            os.name != "nt" and bool(ntpath.splitdrive(raw_path)[0])
        )

        candidates = []
        if not foreign_windows_drive:
            candidates.append(os.path.abspath(full_path))
            try:
                resolved = os.path.realpath(full_path)
                if resolved not in candidates:
                    candidates.append(resolved)
            except OSError:
                pass

        # Always check the original spelling too. This preserves POSIX path
        # meaning on Windows and Windows drive-path meaning on POSIX.
        candidates.append(raw_path)

        blocked_prefixes = [normalize(item) for item in self._BLOCKED_PREFIXES]
        blocked_prefixes += [
            normalize(item) for item in (
                "C:/Windows",
                "C:/ProgramData/Microsoft",
                "C:/System Volume Information",
                "C:/$Recycle.Bin",
            )
        ]
        blocked_prefixes = [item for item in blocked_prefixes if item]

        blocked_substrings = [
            item.casefold().strip("/")
            for item in self._BLOCKED_SUBSTRINGS
            if str(item).strip()
        ]

        for candidate in candidates:
            folded = normalize(candidate)
            if not folded:
                continue

            for prefix in blocked_prefixes:
                # Also block suffix variants ("/etc/shadow-", "/etc/sudoers.d/x",
                # "/etc/hosts.allow") that continue past the prefix with "-", "."
                # or "/" — these are real protected files/directories.
                if (
                    folded == prefix
                    or folded.startswith(prefix + "/")
                    or folded.startswith(prefix + "-")
                    or folded.startswith(prefix + ".")
                ):
                    raise PermissionError(
                        f"Access denied: {full_path!r} resolves to a protected system path."
                    )

            # Match protected elements on path-segment boundaries so that
            # ".ssh" blocks "/home/u/.ssh/id_rsa" but not "notes.ssh.txt".
            segments = folded.split("/")
            for blocked_sub in blocked_substrings:
                if blocked_sub in segments or any(
                    segment.startswith(blocked_sub + ".")
                    or segment == blocked_sub
                    for segment in segments
                ):
                    raise PermissionError(
                        f"Access denied: {full_path!r} contains a protected path element."
                    )

            _, ext = os.path.splitext(candidate)
            if ext.casefold() in self._BLOCKED_EXTENSIONS:
                raise PermissionError(
                    f"Access denied: cannot read/write binary system files ({ext})."
                )

    def _parse_input(self, input_data, default_path="."):
        """Parse JSON or plain string input. Returns (path, location, extra_data)."""
        location   = "projects"
        path       = default_path
        extra_data = {}

        if isinstance(input_data, dict):
            path       = input_data.get("path", default_path)
            location   = input_data.get("location", "projects")
            extra_data = input_data
            return path, location, extra_data

        if not isinstance(input_data, str):
            return path, location, extra_data

        try:
            data = json.loads(input_data.strip())
            if isinstance(data, dict):
                path       = data.get("path", default_path)
                location   = data.get("location", "projects")
                extra_data = data
                return path, location, extra_data
        except json.JSONDecodeError:
            pass

        # Plain string — treat as path
        path = input_data.strip()
        return path, location, extra_data

    # ── list_files ────────────────────────────────────────────────────────────

    def list_files(self, input_data="."):
        """Input: {\"path\": \".\", \"location\": \"projects\"|\"desktop\"}. Lists one directory; path defaults to the selected workspace root."""
        try:
            path, location, _ = self._parse_input(input_data, default_path=".")
            full_path = self._resolve_path(path, location)

            if not os.path.exists(full_path):
                return f"Path does not exist: {full_path}"

            if not os.path.isdir(full_path):
                return f"Not a directory: {full_path}"

            entries = []
            for name in sorted(os.listdir(full_path)):
                entry = os.path.join(full_path, name)
                try:
                    if os.path.isdir(entry):
                        entries.append(f"[DIR]  {name}")
                    else:
                        size = os.path.getsize(entry)
                        entries.append(f"[FILE] {name}  ({size:,} bytes)")
                except PermissionError:
                    entries.append(f"[????] {name}  (permission denied)")

            if not entries:
                return f"Directory is empty: {full_path}"

            return f"Location: {full_path}\n\n" + "\n".join(entries)

        except PermissionError as e:
            return f"Permission denied: {e}"
        except Exception as e:
            return f"Filesystem error: {e}"

    # ── find_files ─────────────────────────────────────────────────────────────

    def find_files(self, input_data):
        """Input object: {\"path\": \".\", \"location\": \"projects\"|\"desktop\"|\"system\", \"pattern\": \"*.py\", \"recursive\": true, \"created_within_hours\": 24, \"modified_within_hours\": 24}. All filters except path/location are optional; system paths must be absolute."""
        try:
            if isinstance(input_data, str):
                data = json.loads(input_data)
            else:
                data = input_data

            if not isinstance(data, dict):
                return "find_files requires a JSON object."

            path = data.get("path", ".")
            location = data.get("location", "projects")
            pattern = str(data.get("pattern", "*")).strip() or "*"
            recursive = bool(data.get("recursive", True))

            created_within = data.get("created_within_hours")
            modified_within = data.get("modified_within_hours")

            full_path = self._resolve_path(path, location)
            if not os.path.isdir(full_path):
                return f"Not a directory: {full_path}"

            now = __import__("time").time()
            created_cutoff = None
            modified_cutoff = None

            if created_within is not None:
                created_cutoff = now - max(0.0, float(created_within)) * 3600.0
            if modified_within is not None:
                modified_cutoff = now - max(0.0, float(modified_within)) * 3600.0

            import fnmatch
            import datetime as _dt

            traversal_errors = []

            def record_walk_error(error):
                location = getattr(error, "filename", None) or full_path
                detail = getattr(error, "strerror", None) or str(error)
                traversal_errors.append(f"{location}: {detail}")

            iterator = (
                os.walk(full_path, onerror=record_walk_error)
                if recursive
                else [(full_path, [], os.listdir(full_path))]
            )
            matches = []

            for root, directories, filenames in iterator:
                directories[:] = sorted(directories)
                for filename in sorted(filenames):
                    if not fnmatch.fnmatch(filename, pattern):
                        continue

                    candidate = os.path.join(root, filename)
                    try:
                        stat_result = os.stat(candidate)
                    except OSError as exc:
                        record_walk_error(exc)
                        continue

                    created_time = getattr(stat_result, "st_birthtime", None)
                    if created_time is None:
                        created_time = stat_result.st_ctime

                    if created_cutoff is not None:
                        if created_time is None or created_time < created_cutoff:
                            continue

                    if modified_cutoff is not None and stat_result.st_mtime < modified_cutoff:
                        continue

                    created_label = (
                        _dt.datetime.fromtimestamp(created_time).isoformat(timespec="seconds")
                        if created_time is not None
                        else "unavailable"
                    )
                    modified_label = _dt.datetime.fromtimestamp(stat_result.st_mtime).isoformat(timespec="seconds")
                    matches.append(
                        f"{candidate} | created={created_label} | modified={modified_label}"
                    )

            status = "PARTIAL" if traversal_errors else "SUCCESS"
            warning_text = ""
            if traversal_errors:
                warning_text = (
                    "\n\nTraversal warnings (first 20):\n"
                    + "\n".join(traversal_errors[:20])
                )
                if len(traversal_errors) > 20:
                    warning_text += f"\n... and {len(traversal_errors) - 20} more."

            return (
                f"STATUS: {status}\n"
                f"Location: {full_path}\n"
                f"Match count: {len(matches)}\n"
                + ("\n".join(matches) if matches else "No matching files found.")
                + warning_text
            )

        except (TypeError, ValueError) as exc:
            return f"FILESYSTEM ERROR: Invalid find_files filter: {exc}"
        except PermissionError as exc:
            return f"Permission denied: {exc}"
        except Exception as exc:
            return f"Filesystem error: {type(exc).__name__}: {exc}"

    # ── read_file ─────────────────────────────────────────────────────────────

    def read_file(self, input_data):
        """Input: {\"path\": \"relative/or/absolute/file.txt\", \"location\": \"projects\"|\"desktop\"|\"system\"}. Reads text only and returns at most 50,000 characters."""
        try:
            path, location, _ = self._parse_input(input_data)

            if not path or path == ".":
                return "File path is required."

            full_path = self._resolve_path(path, location)

            if not os.path.exists(full_path):
                return f"File does not exist: {full_path}"

            if not os.path.isfile(full_path):
                return f"Path is not a file: {full_path}"

            size = os.path.getsize(full_path)

            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    content = f.read(50001)  # max 50k chars (+1 to detect truncation)
            except UnicodeDecodeError:
                # Try latin-1 as fallback
                try:
                    with open(full_path, "r", encoding="latin-1") as f:
                        content = f.read(50001)
                except Exception:
                    return f"File is not a readable text file: {full_path}"

            truncated = ""
            if len(content) > 50000:
                content = content[:50000]
                truncated = "\n\n[Truncated: showing first 50,000 characters]"

            return content + truncated

        except PermissionError as e:
            return f"Permission denied: {e}"
        except Exception as e:
            return f"Filesystem error: {e}"

    # ── write_file ────────────────────────────────────────────────────────────

    def prepare_write_input(self, input_data, context):
        """Prepare generated file content through the configured agent services."""
        if isinstance(input_data, str):
            try:
                input_data = json.loads(input_data)
            except json.JSONDecodeError as exc:
                raise ValueError("Tool input must be a JSON object.") from exc
        if not isinstance(input_data, dict):
            raise ValueError("Tool input must be a JSON object.")

        data = dict(input_data)
        path = data.get("path")
        location = data.get("location", "projects")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("A non-empty output path is required.")
        if not isinstance(location, str) or not location.strip():
            raise ValueError("A valid output location is required.")
        if isinstance(data.get("content"), str) and data["content"].strip():
            return data

        context = context if isinstance(context, dict) else {}
        router = context.get("router")
        generator = getattr(router, "generate_file_content", None)
        if not callable(generator):
            raise RuntimeError("No content generator is available for this tool.")

        status = context.get("status")
        if callable(status):
            status("Generating file content...")
        generated = generator(
            user_request=str(context.get("message", "")),
            path=path,
            location=location,
            conversation=str(context.get("conversation", "")),
            tool_history=str(context.get("tool_history", "")),
        )
        if not isinstance(generated, str) or not generated.strip():
            detail = getattr(router, "_last_file_generation_error", None)
            raise RuntimeError(str(detail or "Content generation returned empty content."))
        generated = generated.strip()
        lowered = generated.lower()
        placeholder_phrases = (
            "<code>", "</code>", "<code here>", "code here",
            "insert code here", "your code here", "write code here",
            "put code here", "the rest of the code", "rest of the code",
        )
        if any(phrase in lowered for phrase in placeholder_phrases):
            raise ValueError("Generated content contains a placeholder.")
        for line in lowered.splitlines():
            stripped = line.strip()
            if stripped in {"...", "…"} or stripped.startswith(("# todo", "# tbd")):
                raise ValueError("Generated content appears incomplete.")
        data["content"] = generated
        return data

    def write_file(self, input_data):
        """Input: {\"path\": \"file.py\", \"location\": \"projects\"|\"desktop\"|\"system\", \"content\": \"complete file contents\"}. Runtime execution requires content; the planner may omit it because prepare_write_input generates it before runtime validation."""
        try:
            path, location, data = self._parse_input(input_data)

            if isinstance(input_data, str):
                try:
                    data = json.loads(input_data)
                except json.JSONDecodeError:
                    return "write_file requires a JSON object."

            if not isinstance(data, dict):
                return "write_file requires a JSON object."

            path     = data.get("path")
            content  = data.get("content")
            location = data.get("location", "projects")

            if not isinstance(path, str) or not path.strip():
                return "File path is required."

            if not isinstance(content, str):
                return "File content must be a string."

            full_path = self._resolve_path(path, location)
            existed = os.path.exists(full_path)

            self._atomic_write_text(full_path, content)
            size = os.path.getsize(full_path)
            marker = "FILE_UPDATED" if existed else "FILE_CREATED"

            return (
                f"{marker}\n"
                f"Location: {full_path}\n"
                f"Bytes: {size:,}"
            )

        except PermissionError as e:
            return f"Permission denied: {e}"
        except json.JSONDecodeError:
            return "Invalid JSON input for write_file."
        except Exception as e:
            return f"Filesystem error: {e}"

    # ── edit_file ─────────────────────────────────────────────────────────────

    def edit_file(self, input_data):
        """
        Edit a file by replacing a specific string with another.
        Input:
        {
            "path": "file.py",
            "location": "projects",
            "old": "text to find",
            "new": "replacement text",
            "replace_all": false   (optional, default false)
        }
        """
        try:
            if isinstance(input_data, str):
                try:
                    data = json.loads(input_data)
                except json.JSONDecodeError:
                    return "edit_file requires a JSON object."
            else:
                data = input_data

            if not isinstance(data, dict):
                return "edit_file requires a JSON object."

            path        = data.get("path")
            location    = data.get("location", "projects")
            old_str     = data.get("old")
            new_str     = data.get("new", "")
            replace_all = data.get("replace_all", False)

            if not isinstance(path, str) or not path.strip():
                return "edit_file requires a path."

            if not isinstance(old_str, str):
                return "edit_file requires 'old' string to find."

            if not isinstance(new_str, str):
                return "edit_file requires 'new' replacement string."
            if old_str == "":
                return "edit_file requires a non-empty 'old' string to avoid replacing every boundary."

            full_path = self._resolve_path(path, location)

            if not os.path.isfile(full_path):
                return f"File does not exist: {full_path}"

            # Size limit for edit_file: 500KB
            file_size = os.path.getsize(full_path)
            if file_size > 500 * 1024:
                return (
                    f"File is too large to edit: {file_size:,} bytes. "
                    f"Maximum allowed: 512,000 bytes (500KB)."
                )

            used_encoding = "utf-8"
            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    original = f.read()
            except UnicodeDecodeError:
                # Try latin-1 as fallback
                try:
                    with open(full_path, "r", encoding="latin-1") as f:
                        original = f.read()
                    used_encoding = "latin-1"
                except Exception:
                    return f"File is not a readable text file: {full_path}"

            if old_str not in original:
                return (
                    f"String not found in file: {full_path}\n"
                    f"Searched for: {old_str[:100]!r}"
                )

            count = original.count(old_str)

            if replace_all:
                updated = original.replace(old_str, new_str)
                replaced = count
            else:
                if count > 1:
                    return (
                        f"Found {count} occurrences of the search string in {full_path}.\n"
                        "Use replace_all=true to replace all, or make old_str more specific."
                    )
                updated  = original.replace(old_str, new_str, 1)
                replaced = 1

            # Write back with the SAME encoding the file was read with, so a
            # latin-1 file is not silently re-encoded (and grown) as UTF-8.
            self._atomic_write_text(full_path, updated, encoding=used_encoding)
            size = os.path.getsize(full_path)

            return (
                f"FILE_EDITED\n"
                f"Location: {full_path}\n"
                f"Replacements: {replaced}\n"
                f"Bytes: {size:,}"
            )

        except PermissionError as e:
            return f"Permission denied: {e}"
        except Exception as e:
            return f"Filesystem error: {e}"

    # ── create_directory ──────────────────────────────────────────────────────

    def create_directory(self, input_data):
        """Input: {\"path\": \"new_folder\", \"location\": \"projects\"|\"desktop\"|\"system\"}. Creates the requested directory."""
        try:
            if isinstance(input_data, str):
                try:
                    data = json.loads(input_data)
                except json.JSONDecodeError:
                    return "create_directory requires a JSON object."
            else:
                data = input_data

            if not isinstance(data, dict):
                return "create_directory requires a JSON object."

            path     = data.get("path")
            location = data.get("location", "projects")

            if not isinstance(path, str) or not path.strip():
                return "Directory path is required."

            full_path = self._resolve_path(path, location)
            os.makedirs(full_path, exist_ok=True)

            return (
                f"DIRECTORY_CREATED\n"
                f"Location: {full_path}"
            )

        except PermissionError as e:
            return f"Permission denied: {e}"
        except json.JSONDecodeError:
            return "Invalid JSON input for create_directory."
        except Exception as e:
            return f"Filesystem error: {e}"

    # ── delete_file ───────────────────────────────────────────────────────────

    def delete_file(self, input_data):
        """
        Delete a file. Refuses to delete directories.
        Input: {"path": "file.py", "location": "projects"}
        """
        try:
            if isinstance(input_data, str):
                try:
                    data = json.loads(input_data)
                except json.JSONDecodeError:
                    return "delete_file requires a JSON object."
            else:
                data = input_data

            path     = data.get("path")
            location = data.get("location", "projects")

            if not isinstance(path, str) or not path.strip():
                return "File path is required."

            full_path = self._resolve_path(path, location)

            if not os.path.exists(full_path):
                return f"File does not exist: {full_path}"

            if os.path.isdir(full_path):
                return (
                    f"Path is a directory, not a file: {full_path}\n"
                    "Use terminal with 'rmdir' to remove directories."
                )

            os.remove(full_path)

            return (
                f"FILE_DELETED\n"
                f"Location: {full_path}"
            )

        except PermissionError as e:
            return f"Permission denied: {e}"
        except Exception as e:
            return f"Filesystem error: {e}"
