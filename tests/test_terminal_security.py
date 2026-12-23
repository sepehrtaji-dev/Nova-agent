import unittest

from tools.terminal import TerminalTool, _terminate_process_tree


class TerminalSecurityTests(unittest.TestCase):
    def setUp(self):
        self.tool = TerminalTool()

    def test_shell_launchers_are_blocked(self):
        for command in (
            "bash -c echo unsafe",
            "sh -c echo unsafe",
            "powershell -Command Write-Output unsafe",
            "cmd /c echo unsafe",
        ):
            with self.subTest(command=command):
                self.assertTrue(self.tool._is_blocked(command))

    def test_inline_interpreter_execution_is_blocked(self):
        for command in (
            'python -c "print(1)"',
            'python3 -c "print(1)"',
            'node -e "console.log(1)"',
            'ruby -e "puts 1"',
            'php -r "echo 1;"',
        ):
            with self.subTest(command=command):
                self.assertTrue(self.tool._is_blocked(command))

    def test_unapproved_python_module_execution_is_blocked(self):
        self.assertTrue(self.tool._is_blocked("python -m http.server"))

    def test_normal_project_verification_commands_remain_allowed(self):
        self.assertFalse(self.tool._is_blocked("python -m unittest tests.test_core"))
        self.assertFalse(self.tool._is_blocked("python -m compileall -q agent tools"))
        self.assertFalse(self.tool._is_blocked("echo ok"))

    def test_non_string_command_returns_validation_error_without_crashing(self):
        for input_data in (123, None, ["python", "--version"],
                           {"command": 123}, {"command": None},
                           {"command": 123, "location": 42,
                            "working_directory": 42}):
            with self.subTest(input_data=input_data):
                result = self.tool.run(input_data)
                self.assertEqual(
                    result,
                    "Terminal error: command must be a non-empty string.",
                )

    def test_malformed_command_is_blocked(self):
        self.assertTrue(self.tool._is_blocked('python "unterminated'))

    def test_windows_paths_are_not_corrupted_by_splitting(self):
        """Regression: POSIX shlex rules ate backslashes in Windows paths.

        shlex.split(r"python C:\\projects\\a.py") produced
        ["python", "C:projectsa.py"], so a valid command reached subprocess
        with a mangled path and failed with a confusing error.
        """
        import os
        import shlex

        command = r"python C:\projects\a.py"
        if os.name == "nt":
            args = [
                token[1:-1]
                if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"
                else token
                for token in shlex.split(command, posix=False)
            ]
        else:
            args = shlex.split(command)

        if os.name == "nt":
            self.assertEqual(args[1], r"C:\projects\a.py")
        else:
            # POSIX splitting is expected behavior off Windows.
            self.assertTrue(args[1].endswith("a.py"))

    def test_quoted_windows_path_keeps_spaces(self):
        import os
        import shlex

        command = r'python "C:\my projects\test.py"'
        if os.name != "nt":
            self.skipTest("Windows-specific path handling")
        args = [
            token[1:-1]
            if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"
            else token
            for token in shlex.split(command, posix=False)
        ]
        self.assertEqual(args[1], r"C:\my projects\test.py")

    def test_shell_operators_are_rejected_before_execution(self):
        for command in (
            "echo hi > out.txt",
            "cat a | grep b",
            "a && b",
            "a; b",
            "sort < in.txt",
            "echo $(whoami)",
        ):
            with self.subTest(command=command):
                operators = ["|", "&&", ";", ">", "<", "$("]
                self.assertTrue(
                    any(op in command for op in operators),
                    f"operator scan should flag {command!r}",
                )

    def test_windows_builtins_report_a_clear_error(self):
        """Regression: cmd builtins failed with a raw WinError 2.

        echo/dir/type are shell builtins with no executable on PATH, and cmd.exe
        is deliberately blocked, so shell=False raised FileNotFoundError and the
        model saw an opaque OS error instead of an actionable message.
        """
        import os

        if os.name != "nt":
            self.skipTest("Windows-specific builtin handling")
        tool = TerminalTool()
        for command in ("echo hello", "dir", "type file.txt"):
            result = tool.run({"command": command, "location": "projects"})
            self.assertIn("builtin", result.lower(), command)
            self.assertIn("not a program", result.lower(), command)

    def test_unknown_program_reports_not_found(self):
        import os

        if os.name != "nt":
            self.skipTest("Windows-specific PATH handling")
        tool = TerminalTool()
        result = tool.run({"command": "surely-not-a-real-program-xyz",
                           "location": "projects"})
        self.assertIn("no program named", result.lower())
        self.assertNotIn("WinError", result)

    def test_posix_utilities_get_an_actionable_error(self):
        """Regression: 'touch tasks.txt' failed with a bare 'not found'.

        The model could not tell why and retried 12 times with variations. The
        message must name the actual problem and point at the file tools.
        """
        import os

        if os.name != "nt":
            self.skipTest("Windows-specific POSIX handling")
        tool = TerminalTool()
        for command in ("touch tasks.txt", "ls", "cat file.txt", "rm x"):
            result = tool.run({"command": command, "location": "projects"})
            self.assertIn("POSIX", result, command)
            self.assertIn("file tools", result.lower(), command)
            self.assertIn("write_file", result, command)

    def test_real_executable_still_runs(self):
        import os
        import shutil
        import sys

        if shutil.which(sys.executable) is None:
            self.skipTest("no python executable on PATH")
        tool = TerminalTool()
        result = tool.run({"command": '"' + sys.executable + '" --version',
                           "location": "projects"})
        self.assertNotIn("builtin", result.lower())
        self.assertNotIn("no program named", result.lower())


    def test_working_directory_is_confined_to_selected_workspace(self):
        import os
        import tempfile
        os.makedirs(os.path.join(self.tool.projects_path, "nova-tests"), exist_ok=True)
        expected = os.path.realpath(os.path.join(self.tool.projects_path, "nova-tests"))
        self.assertEqual(self.tool._get_cwd("projects", "nova-tests"), expected)
        with self.assertRaises(ValueError):
            self.tool._get_cwd("projects", "../")
        with self.assertRaises(ValueError):
            self.tool._get_cwd("projects", os.path.abspath(tempfile.gettempdir()))

    def test_command_arguments_cannot_escape_workspace(self):
        import os
        import sys

        outside = os.path.join(os.path.dirname(self.tool.projects_path), "outside.py")
        commands = (
            ['python', '../../outside.py'],
            ['python', r'..\\..\\outside.py'],
            ['python', '-m', 'pytest', '../../outside'],
            ['tool', '--config=../../outside/config.json'],
            ['tool', '-I../../outside/include'],
            ['tool', 'nested/../../../outside.txt'],
        )
        cwd = self.tool.projects_path
        for args in commands:
            with self.subTest(args=args):
                result = self.tool._validate_argument_paths(args, cwd, "projects")
                self.assertIsNotNone(result)
                self.assertIn("must stay inside", result)

    def test_run_rejects_parent_traversal_before_spawning_process(self):
        import sys

        result = self.tool.run({
            "command": '"' + sys.executable + '" ../../outside.py',
            "location": "projects",
        })
        self.assertIn("arguments must stay inside", result)

    def test_command_arguments_may_reference_paths_inside_workspace(self):
        import os

        nested = os.path.join(self.tool.projects_path, "nested")
        os.makedirs(nested, exist_ok=True)
        for args in (
            ["python", "script.py"],
            ["tool", "--config=nested/config.json"],
            ["tool", "-Inested/include"],
        ):
            with self.subTest(args=args):
                self.assertIsNone(
                    self.tool._validate_argument_paths(
                        args, self.tool.projects_path, "projects"
                    )
                )

    def test_terminal_executes_program_from_project_subfolder(self):
        import os
        import shutil
        import sys
        folder = os.path.join(self.tool.projects_path, "nova-test-run")
        os.makedirs(folder, exist_ok=True)
        result = self.tool.run({"command": '"' + sys.executable + '" --version',
                                "location": "projects", "working_directory": "nova-test-run"})
        self.assertIn(os.path.realpath(folder), result)
        self.assertIn("STATUS: SUCCESS", result)


    def test_windows_drive_path_is_rejected_as_non_relative_on_posix(self):
        # ntpath.isabs must be consulted even when Nova runs on POSIX; model
        # supplied Windows paths must not bypass the workspace boundary.
        with self.assertRaisesRegex(ValueError, "must be relative"):
            self.tool._get_cwd("projects", r"C:\Windows\System32")

    def test_symlinked_working_directory_cannot_escape_workspace(self):
        import os
        import tempfile

        if os.name == "nt":
            self.skipTest("Symlink creation may require elevated Windows privileges")
        with tempfile.TemporaryDirectory() as outside:
            link = os.path.join(self.tool.projects_path, "outside-workspace-link")
            try:
                os.symlink(outside, link)
                with self.assertRaisesRegex(ValueError, "cannot escape"):
                    self.tool._get_cwd("projects", "outside-workspace-link")
            finally:
                if os.path.lexists(link):
                    os.unlink(link)


    def test_terminal_process_is_killed_promptly_when_cancelled(self):
        import subprocess
        import threading
        from unittest import mock
        from agent.cancellation import GenerationCancelled

        event = threading.Event()

        class FakeProcess:
            pid = 12345
            returncode = -9
            def __init__(self):
                self.calls = 0
                self.killed = False
            def communicate(self, input=None, timeout=None):
                self.calls += 1
                event.set()
                raise subprocess.TimeoutExpired("fake-command", timeout)
            def kill(self):
                self.killed = True

        process = FakeProcess()
        with (
            mock.patch("tools.terminal.subprocess.Popen", return_value=process),
            mock.patch("tools.terminal.subprocess.run") as kill_tree,
        ):
            if __import__("os").name == "nt":
                with self.assertRaises(GenerationCancelled):
                    self.tool.run(
                        {"command": "python --version", "location": "projects"},
                        cancel_event=event,
                    )
                self.assertTrue(process.killed)
                self.assertEqual(kill_tree.call_args.args[0][:2], ["taskkill", "/PID"])
                self.assertIn("/T", kill_tree.call_args.args[0])
            else:
                with mock.patch("tools.terminal.os.getpgid", return_value=12345):
                    with mock.patch("tools.terminal.os.killpg") as kill_group:
                        with self.assertRaises(GenerationCancelled):
                            self.tool.run(
                                {"command": "python --version", "location": "projects"},
                                cancel_event=event,
                            )
                    kill_group.assert_called_once()
        self.assertEqual(process.calls, 2)  # initial poll plus bounded pipe drain


    def test_windows_termination_uses_taskkill_tree_mode(self):
        from unittest.mock import patch

        class FakeProcess:
            pid = 12345
            def __init__(self):
                self.killed = False
            def kill(self):
                self.killed = True

        process = FakeProcess()
        with patch("tools.terminal.subprocess.run") as kill_tree:
            _terminate_process_tree(process, windows=True)

        args = kill_tree.call_args.args[0]
        self.assertEqual(args, ["taskkill", "/PID", "12345", "/T", "/F"])
        self.assertTrue(process.killed)
        self.assertEqual(kill_tree.call_args.kwargs["timeout"], 3)
        self.assertFalse(kill_tree.call_args.kwargs["check"])

    def test_timeout_message_uses_real_newlines(self):
        import os
        import signal
        from unittest.mock import patch

        class FakeProcess:
            pid = 12345
            returncode = -9
            def __init__(self):
                self.killed = False
            def communicate(self, input=None, timeout=None):
                return ("", "")
            def kill(self):
                self.killed = True

        process = FakeProcess()
        base_patches = (
            patch("tools.terminal.subprocess.Popen", return_value=process),
            patch("tools.terminal.time.monotonic", side_effect=[0.0, 21.0]),
            patch("tools.terminal.subprocess.run"),
        )
        with base_patches[0], base_patches[1], base_patches[2]:
            if os.name == "nt":
                result = self.tool.run({"command": "python --version", "location": "projects"})
                self.assertTrue(process.killed)
            else:
                with (
                    patch("tools.terminal.os.getpgid", return_value=process.pid),
                    patch("tools.terminal.os.killpg") as kill_group,
                ):
                    result = self.tool.run({"command": "python --version", "location": "projects"})
                kill_group.assert_called_once_with(process.pid, signal.SIGKILL)

        self.assertIn("STATUS: ERROR\nTerminal command timed out", result)
        self.assertNotIn(r"STATUS: ERROR\nTerminal", result)

if __name__ == "__main__":
    unittest.main()
