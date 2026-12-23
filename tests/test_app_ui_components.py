import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QFrame, QLabel, QTabBar, QTabWidget, QToolButton
from PySide6.QtGui import QPixmap
from PySide6.QtGui import QTextOption
from unittest import mock
import json

from ui.theme import ACCENT_BORDER, BORDER

from App import ActivityTimelineWidget, AgentWorker, CodeBlock, EffortSelector, EffortSlider, MarkdownLabel, MessageWidget, ModelSettingsDialog, NovaWindow, RemoteModelDiscoveryWorker, StreamingMessageWidget, TaskPlanWidget, ThinkingPanel, TypingIndicator


class AppUIComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_thinking_panel_explains_when_only_private_native_trace_exists(self):
        panel = ThinkingPanel()
        self.assertIn("Reasoning is active", panel._body.placeholderText())
        self.assertIn("only if the model provides one", panel._body.placeholderText())
        self.assertFalse(panel.has_content)
        panel.finish()
        panel.deleteLater()

    def test_thinking_panel_keeps_explanatory_status_after_empty_completion(self):
        panel = ThinkingPanel()
        panel.finish()
        self.assertIn("did not provide a separate", panel._body.placeholderText())
        self.assertFalse(panel.has_content)
        panel.deleteLater()

    def test_empty_thinking_panel_is_not_removed_after_response(self):
        from types import SimpleNamespace

        panel = mock.Mock()
        panel.has_content = False
        layout = mock.Mock()
        layout.count.return_value = 1
        window = SimpleNamespace(thinking_panel=panel, chat_container_layout=layout)

        NovaWindow._separate_thinking_panel_from_reply(window)

        self.assertIsNone(window.thinking_panel)
        panel.finish.assert_called_once()
        layout.removeWidget.assert_not_called()
        panel.deleteLater.assert_not_called()
        layout.insertSpacing.assert_called_once()

    def test_assistant_reply_rows_have_clear_top_spacing(self):
        assistant = MessageWidget("nova", "Hello")
        user = MessageWidget("user", "Hi")
        streaming = StreamingMessageWidget()

        self.assertEqual(assistant.layout().contentsMargins().top(), 16)
        self.assertEqual(user.layout().contentsMargins().top(), 0)
        self.assertEqual(streaming.layout().contentsMargins().top(), 16)

        assistant.deleteLater()
        user.deleteLater()
        streaming.deleteLater()

    def test_shutdown_timeout_explains_which_background_worker_blocks_close(self):
        from types import SimpleNamespace

        window = SimpleNamespace()
        with mock.patch("App.QMessageBox.information") as show_message:
            NovaWindow._show_shutdown_timeout(window, "Remote model discovery")

        show_message.assert_called_once()
        args = show_message.call_args.args
        self.assertEqual(args[1], "Nova is still stopping")
        self.assertIn("Remote model discovery", args[2])
        self.assertIn("close Nova again", args[2])

    def test_failed_capability_probe_is_not_cached(self):
        from types import SimpleNamespace

        core = object()
        window = SimpleNamespace(
            core=object(),
            _model_capability_cache={("OllamaBrain", "model-a", ""): {"supports_thinking": True}},
            _model_capability_key=lambda _core: ("OllamaBrain", "model-a", ""),
        )
        NovaWindow._on_model_capabilities_ready(
            window, core, {"probe_error": "temporary probe failure"}
        )
        self.assertNotIn(
            ("OllamaBrain", "model-a", ""), window._model_capability_cache
        )

    def test_failed_capability_probe_schedules_a_retry_for_active_model(self):
        from types import SimpleNamespace

        core = object()
        key = ("OllamaBrain", "model-a", "")
        window = SimpleNamespace(
            core=core,
            _model_capability_cache={},
            _model_capability_retry_counts={},
            _model_capability_key=lambda _core: key,
            _apply_model_capabilities=lambda *_args: None,
        )
        with mock.patch("App.QTimer.singleShot") as schedule:
            NovaWindow._on_model_capabilities_ready(
                window, core, {"probe_error": "temporary probe failure"}
            )
        schedule.assert_called_once()
        self.assertEqual(schedule.call_args.args[0], 1500)
        self.assertEqual(window._model_capability_retry_counts[key], 1)

    def test_model_settings_dialog_has_navigable_categories(self):
        dialog = ModelSettingsDialog(
            {"provider": "local", "remote_models": "[]", "effort": "medium"},
            [],
        )
        tabs = dialog.findChild(QTabWidget, "settingsTabs")
        self.assertIsNotNone(tabs)
        self.assertEqual(
            [tabs.tabText(index) for index in range(tabs.count())],
            ["Models", "Context", "Instructions", "Profile", "Appearance"],
        )
        self.assertEqual(dialog.font_slider.minimum(), 15)
        self.assertEqual(dialog.font_slider.maximum(), 24)
        self.assertEqual(dialog.font_slider.value(), 19)
        dialog.close()
        dialog.deleteLater()

    def test_remote_model_catalog_is_loaded_without_exposing_api_key(self):
        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps({"data": [{"id": "model-z"}, {"id": "model-a"}]}).encode()

        worker = RemoteModelDiscoveryWorker([{
            "id": "profile-1",
            "provider": "openai",
            "base_url": "https://provider.example/v1",
            "api_key": "secret-token",
        }])
        catalogs = []
        worker.catalogs_ready.connect(catalogs.append)
        with mock.patch("urllib.request.urlopen", return_value=FakeResponse()) as urlopen:
            worker.run()
        self.assertEqual(catalogs, [{"profile-1": ["model-a", "model-z"]}])
        self.assertNotIn("secret-token", str(urlopen.call_args))

    def test_markdown_label_blocks_local_and_active_content_links(self):
        from PySide6.QtCore import QUrl

        label = MarkdownLabel("<a href='file:///C:/Windows/System32/calc.exe'>open</a>")
        self.assertFalse(label.openExternalLinks())
        self.assertFalse(label.openLinks())
        blocked = (
            "file:///C:/Windows/System32/calc.exe",
            "javascript:alert(1)",
            "data:text/html,hello",
            "qrc:/secret",
            "../private.exe",
            "https:///missing-host",
            "https://user:password@example.com/path",
        )
        with mock.patch("App.QDesktopServices.openUrl") as open_url:
            for href in blocked:
                with self.subTest(href=href):
                    self.assertFalse(label._open_safe_link(QUrl(href)))
            open_url.assert_not_called()
        label.deleteLater()

    def test_markdown_label_opens_only_valid_http_and_https_links(self):
        from PySide6.QtCore import QUrl

        label = MarkdownLabel("<a href='https://example.com'>safe</a>")
        with mock.patch("App.QDesktopServices.openUrl", return_value=True) as open_url:
            self.assertTrue(label._open_safe_link(QUrl("https://example.com/docs?q=1")))
            self.assertTrue(label._open_safe_link(QUrl("http://example.org/path")))
        self.assertEqual(open_url.call_count, 2)
        label.deleteLater()

    def test_markdown_label_wraps_text_and_reflows_on_resize(self):
        label = MarkdownLabel("<p>A longer sentence that should wrap at normal word boundaries.</p>")
        self.assertEqual(
            label.document().defaultTextOption().wrapMode(),
            QTextOption.WrapAtWordBoundaryOrAnywhere,
        )
        label.resize(320, 100)
        label.update_height()
        wide_height = label.height()
        wide_document_height = label.document().documentLayout().documentSize().height()
        self.assertGreaterEqual(wide_height - wide_document_height, 14)
        label.resize(160, 100)
        label.update_height()
        narrow_document_height = label.document().documentLayout().documentSize().height()
        self.assertGreaterEqual(label.height() - narrow_document_height, 14)
        self.assertGreaterEqual(label.height(), wide_height)
        label.deleteLater()

    def test_markdown_label_keeps_full_document_height_after_parent_resize(self):
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        host = QWidget()
        layout = QVBoxLayout(host)
        content = "<p>" + ("A long response paragraph with wrapping text. " * 35) + "</p>"
        label = MarkdownLabel(content)
        layout.addWidget(label)
        host.resize(360, 260)
        host.show()
        for _ in range(4):
            self.app.processEvents()
        narrow_height = label.height()
        document_height = label.document().documentLayout().documentSize().height()
        self.assertGreaterEqual(narrow_height + 1, document_height)

        host.resize(720, 260)
        for _ in range(4):
            self.app.processEvents()
        self.assertLess(label.height(), narrow_height)
        self.assertGreaterEqual(
            label.height() + 1,
            label.document().documentLayout().documentSize().height(),
        )
        host.close()
        host.deleteLater()

    def test_activity_timeline_tracks_tool_lifecycle_in_order(self):
        timeline = ActivityTimelineWidget()
        timeline.add_phase("Thinking", event_id="thinking-1")
        timeline.add_event({
            "kind": "tool", "id": "search-1", "label": "Searching CurseForge",
            "detail": "minecraft shaders", "state": "running",
        })
        timeline.add_event({
            "kind": "tool", "id": "search-1", "label": "Searching CurseForge",
            "detail": "minecraft shaders", "state": "completed",
        })
        timeline.add_phase("Writing response", event_id="writing-1")
        timeline.finish()

        self.assertEqual(
            [(entry["label"], entry["state"]) for entry in timeline._entries],
            [
                ("Thinking", "completed"),
                ("Searching CurseForge", "completed"),
                ("Writing response", "completed"),
            ],
        )
        self.assertEqual(timeline._state.text(), "COMPLETED")
        timeline.deleteLater()

    def test_effort_slider_animation_property_is_registered(self):
        slider = EffortSlider()
        slider.setRange(0, 5)
        slider.setValue(3)
        slider.show()
        self.app.processEvents()
        self.assertGreaterEqual(slider.visualValue, 0.0)
        self.assertTrue(slider.hasTracking())
        slider.hide()
        slider.deleteLater()

    def test_effort_selector_uses_only_the_active_models_levels(self):
        selector = EffortSelector(levels=("low", "medium", "xhigh"))
        self.assertEqual(selector.value(), "low")
        selector._slider.setValue(2)
        self.assertEqual(selector.value(), "xhigh")
        selector.set_levels(("none", "high"), selected="high")
        self.assertEqual(selector.value(), "high")
        self.assertEqual(selector._levels, ["none", "high"])
        selector.deleteLater()

    def test_agent_tabs_keep_independent_core_and_chat_sessions(self):
        class Memory:
            def __init__(self):
                self.messages = []
                self.limit = 24

        class Brain:
            model = "fake-local-model"

        class FakeCore:
            def __init__(self):
                self.brain = Brain()
                self.short_memory = Memory()
                self.execution_state = {}
                self.access = {"pc": True, "web": False}
                self.effort = "medium"

            def set_access(self, **access):
                self.access = dict(access)

            def get_access(self):
                return dict(self.access)

            def set_effort(self, value):
                self.effort = value

            def set_thinking_enabled(self, _enabled):
                pass

            def ask(self, _message):
                return "ok"

        class FakeStore:
            def __init__(self):
                self.chats = [{"id": "chat-1", "title": "First chat"}]
                self.messages = {"chat-1": []}

            def list_chats(self):
                return list(self.chats)

            def create_chat(self):
                chat_id = f"chat-{len(self.chats) + 1}"
                self.chats.append({"id": chat_id, "title": f"Chat {len(self.chats) + 1}"})
                return chat_id

            def get_messages(self, chat_id):
                return list(self.messages.get(chat_id, []))

        settings = {
            "provider": "local",
            "effort": "medium",
            "remote_models": "[]",
            "assistant_font_size": "18",
        }
        with (
            mock.patch("App.load_settings", return_value=settings),
            mock.patch("App.apply_to_environment"),
            mock.patch("App.NovaCore", FakeCore),
            mock.patch("App.ChatStore", FakeStore),
            mock.patch("App.load_nova_logo", return_value=QPixmap()),
            mock.patch.object(NovaWindow, "_start_model_discovery"),
        ):
            window = NovaWindow()
            first_core = window.core
            first_chat = window.current_chat_id
            self.assertEqual(window.agent_tabs.count(), 1)

            # Seed the original conversation with real message state. A fresh
            # agent tab must not inherit its context or the visible meter value.
            persisted_message = {"role": "user", "content": "x" * 6000}
            window.chat_store.messages["chat-1"] = [persisted_message]
            first_core.short_memory.messages = [persisted_message]
            window._refresh_context_meter()
            self.assertGreater(window.context_meter._used, 0)

            window._new_agent_tab()
            self.assertEqual(window.agent_tabs.count(), 2)
            self.assertEqual(window.context_meter._used, 0)
            self.assertIsNot(window.core, first_core)
            second_core = window.core
            second_chat = window.current_chat_id
            self.assertIsNone(second_chat)
            self.assertEqual(len(window.chat_store.chats), 1)
            window.agent_tabs.setCurrentIndex(0)
            self.assertIs(window.core, first_core)
            self.assertEqual(window.current_chat_id, first_chat)
            self.assertGreater(window.context_meter._used, 0)
            window.agent_tabs.setCurrentIndex(1)
            self.assertIs(window.core, second_core)
            self.assertEqual(window.current_chat_id, second_chat)
            self.assertEqual(window.context_meter._used, 0)

            # New Chat is a real Core reset, not only a meter reset.
            window._new_chat()
            self.assertEqual(window.context_meter._used, 0)
            self.assertEqual(window.core.short_memory.messages, [])
            self.assertIsNone(window.current_chat_id)

            # The visible close button is inset inside a wrapper rather than
            # being placed directly against QTabBar's right edge.
            close_container = window.agent_tab_bar.tabButton(1, QTabBar.RightSide)
            self.assertIsNotNone(close_container)
            self.assertEqual(close_container.objectName(), "agentTabCloseContainer")
            self.assertEqual(close_container.width(), 28)
            close_layout = close_container.layout()
            self.assertIsNotNone(close_layout)
            self.assertEqual(close_layout.contentsMargins().right(), 8)
            close_button = close_container.findChild(QToolButton, "agentTabCloseButton")
            self.assertIsNotNone(close_button)

            # Exercise the actual Qt signal/slot path, not the private close
            # method directly, and verify the tab/session are removed together.
            close_button.click()
            self.app.processEvents()
            self.assertEqual(window.agent_tabs.count(), 1)
            self.assertEqual(len(window._agent_sessions), 1)
            window.close()

    def test_agent_worker_uses_model_to_generate_new_chat_title(self):
        class FakeBrain:
            def __init__(self):
                self.prompt = ""

            def generate(self, prompt, system_prompt=None):
                self.prompt = prompt
                return "  Nova Project Planning  "

        class FakeCore:
            def __init__(self):
                self.brain = FakeBrain()
                self.cancel_event = None
                self.status_callback = None

            def ask(self, _message):
                return "The answer"

        core = FakeCore()
        worker = AgentWorker(core, "Help me plan Nova", generate_title=True, chat_id="chat-new")
        events = []
        worker.title_generated.connect(lambda chat_id, title: events.append(("title", chat_id, title)))
        worker.completed.connect(lambda answer: events.append(("completed", answer)))
        worker.run()

        self.assertEqual(events, [
            ("title", "chat-new", "Nova Project Planning"),
            ("completed", "The answer"),
        ])
        self.assertIn("Return only the title", core.brain.prompt)

    def test_agent_worker_uses_first_message_as_title_when_title_generation_fails(self):
        class FakeBrain:
            def generate(self, _prompt, system_prompt=None):
                raise RuntimeError("title provider unavailable")

        class FakeCore:
            def __init__(self):
                self.brain = FakeBrain()
                self.cancel_event = None
                self.status_callback = None

            def ask(self, _message):
                return "The answer"

        worker = AgentWorker(
            FakeCore(), "  Plan a small Python project  ",
            generate_title=True, chat_id="chat-fallback",
        )
        events = []
        worker.title_generated.connect(lambda chat_id, title: events.append(("title", chat_id, title)))
        worker.completed.connect(lambda answer: events.append(("completed", answer)))
        worker.run()

        self.assertEqual(events, [
            ("title", "chat-fallback", "Plan a small Python project"),
            ("completed", "The answer"),
        ])

    def test_agent_worker_coalesces_stream_deltas_before_qt_delivery(self):
        worker = AgentWorker(object(), "test")
        received = []
        worker.status.connect(received.append)
        worker._last_delta_flush = __import__("time").monotonic()
        for token in ("one", " ", "two", " ", "three"):
            worker._queue_status("MODEL_ANSWER_DELTA:" + token)
        self.assertEqual(received, [])
        worker._flush_deltas()
        self.assertEqual(received, ["MODEL_ANSWER_DELTA:one two three"])

    def test_task_plan_panel_marks_only_completed_steps(self):
        panel = TaskPlanWidget()
        panel.set_plan({
            "steps": [
                {"description": "Read the source", "status": "completed"},
                {"description": "Review the tests", "status": "running"},
                {"description": "Update the implementation", "status": "pending"},
            ]
        })
        self.assertEqual(panel._progress.text(), "1 / 3 completed")
        self.assertEqual(panel._steps.count(), 3)
        panel.deleteLater()

    def test_task_plan_shows_a_checkbox_for_every_task(self):
        panel = TaskPlanWidget()
        panel.set_plan({
            "steps": [
                {"description": "Done task", "status": "completed"},
                {"description": "Active task", "status": "in_progress"},
                {"description": "Waiting task", "status": "pending"},
                {"description": "Broken task", "status": "failed"},
            ]
        })
        labels = [panel._steps.itemAt(i).widget().text() for i in range(panel._steps.count())]
        self.assertEqual(labels, [
            "\u2611  Done task",
            "\u25c9  Active task",
            "\u2610  Waiting task",
            "\u2612  Broken task",
        ])
        panel.deleteLater()

    def test_task_plan_displays_every_step_without_collapsing(self):
        panel = TaskPlanWidget()
        panel.set_plan({"steps": [{"description": f"Step {i}", "status": "pending"} for i in range(25)]})
        self.assertEqual(panel._steps.count(), 25)
        labels = [panel._steps.itemAt(i).widget().text() for i in range(panel._steps.count())]
        self.assertEqual(labels[0], "\u2610  Step 0")
        self.assertEqual(labels[-1], "\u2610  Step 24")
        self.assertEqual(panel._progress.text(), "0 / 25 completed")
        panel.deleteLater()


    def test_code_block_has_copy_control_and_readable_editor(self):
        block = CodeBlock("print('nova')", "python")
        editor = block.findChild(__import__("PySide6.QtWidgets", fromlist=["QPlainTextEdit"]).QPlainTextEdit, "codeBlockEditor")
        copy = block.findChild(QToolButton, "copyCodeButton")
        self.assertIsNotNone(editor)
        self.assertIsNotNone(copy)
        self.assertEqual(editor.toPlainText(), "print('nova')")
        self.assertGreaterEqual(editor.font().pointSize(), 11)
        block.deleteLater()

    def test_settings_open_as_a_reusable_main_workspace_page(self):
        class Memory:
            messages = []
            limit = 24
        class Brain:
            model = "fake-model"
        class Core:
            def __init__(self):
                self.brain = Brain(); self.short_memory = Memory(); self.execution_state = {}
            def set_access(self, **_kwargs): pass
            def get_access(self): return {"pc": True, "web": True}
            def set_effort(self, _name): pass
            def set_thinking_enabled(self, _value): pass
        class Store:
            def list_chats(self): return []
            def get_messages(self, _chat): return []
            def create_chat(self): return "chat-test"
        settings = {"provider":"local", "effort":"medium", "remote_models":"[]", "assistant_font_size":"18"}
        with (mock.patch("App.load_settings", return_value=settings),
              mock.patch("App.apply_to_environment"), mock.patch("App.NovaCore", Core),
              mock.patch("App.ChatStore", Store), mock.patch("App.load_nova_logo", return_value=QPixmap()),
              mock.patch.object(NovaWindow, "_start_model_discovery")):
            window = NovaWindow()
            window._open_model_settings()
            first_page = window.settings_page
            self.assertIs(window.main_content_stack.currentWidget(), first_page)
            self.assertEqual(window.main_content_stack.count(), 2)
            self.assertFalse(first_page.isModal())
            self.assertFalse(first_page.isWindow())
            window._close_model_settings()
            self.assertIs(window.main_content_stack.currentWidget(), window.workspace_page)
            window._open_model_settings()
            self.assertIs(window.settings_page, first_page)
            self.assertEqual(window.main_content_stack.count(), 2)
            self.assertIs(window.main_content_stack.currentWidget(), first_page)
            window._close_model_settings()
            self.assertIs(window.main_content_stack.currentWidget(), window.workspace_page)
            window.close(); window.deleteLater()


class AnimationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make_window(self):
        return NovaWindow()

    def test_typing_indicator_animates_dots(self):
        indicator = TypingIndicator()
        self.assertEqual(len(indicator._dots), 3)
        self.assertTrue(indicator._timer.isActive())
        first_phase = indicator._phase
        indicator._advance()
        self.assertNotEqual(indicator._phase, first_phase)
        indicator.stop()
        self.assertFalse(indicator._timer.isActive())
        indicator.deleteLater()

    def test_typing_indicator_insert_and_discard_in_window(self):
        with (
            mock.patch("App.load_nova_logo", return_value=QPixmap()),
            mock.patch.object(NovaWindow, "_start_model_discovery"),
            mock.patch("App.apply_to_environment"),
        ):
            window = self.make_window()
            indicator = window._insert_typing_indicator()
            self.assertIs(window._typing_indicator, indicator)
            self.assertIsInstance(indicator, TypingIndicator)
            self.assertTrue(indicator._timer.isActive())
            window._discard_typing_indicator()
            self.assertIsNone(window._typing_indicator)
            self.assertFalse(indicator._timer.isActive())
            window.close()
            window.deleteLater()

    def test_animate_entrance_applies_opacity_effect(self):
        with (
            mock.patch("App.load_nova_logo", return_value=QPixmap()),
            mock.patch.object(NovaWindow, "_start_model_discovery"),
            mock.patch("App.apply_to_environment"),
        ):
            window = self.make_window()
            widget = MessageWidget("nova", "Hello")
            window.chat_container_layout.addWidget(widget)
            window._animate_entrance(widget)
            effect = widget.graphicsEffect()
            self.assertIsNotNone(effect)
            self.assertEqual(effect.opacity(), 0.0)
            self.assertEqual(len(window._entrance_animations), 1)
            for animation in list(window._entrance_animations):
                animation.stop()
            widget.setGraphicsEffect(None)
            window.close()
            window.deleteLater()


class VerificationBadgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_activity_rows_show_verification_badge(self):
        panel = ActivityTimelineWidget()
        panel.add_event({
            "id": "t1",
            "kind": "tool",
            "label": "write_file",
            "state": "completed",
            "verification": "confirmed",
        })
        texts = [label.text() for label in panel.findChildren(QLabel)]
        self.assertIn("✓ verified", texts)
        panel.deleteLater()

    def test_activity_rows_show_unverified_badge(self):
        panel = ActivityTimelineWidget()
        panel.add_event({
            "id": "t2",
            "kind": "tool",
            "label": "web_search",
            "state": "completed",
            "verification": "unverifiable",
        })
        texts = [label.text() for label in panel.findChildren(QLabel)]
        self.assertIn("◇ unverified", texts)
        panel.deleteLater()


class ComposerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make_window(self):
        with (
            mock.patch("App.load_nova_logo", return_value=QPixmap()),
            mock.patch.object(NovaWindow, "_start_model_discovery"),
            mock.patch("App.apply_to_environment"),
        ):
            return NovaWindow()

    def test_composer_uses_system_radius_and_keyboard_hint(self):
        window = self.make_window()
        self.assertIn("border-radius: 14px", window.composer_box.styleSheet())
        hints = [
            label.text()
            for label in window.findChildren(QLabel)
            if "Shift+Enter" in label.text()
        ]
        self.assertTrue(hints)
        window.close()
        window.deleteLater()

    def test_composer_focus_highlights_border_with_theme_accent(self):
        window = self.make_window()
        window._on_composer_focus(True)
        self.assertIn(ACCENT_BORDER, window.composer_box.styleSheet())
        window._on_composer_focus(False)
        self.assertIn(f"1px solid {BORDER}", window.composer_box.styleSheet())
        window.close()
        window.deleteLater()

    def test_empty_chat_welcome_suggestion_populates_composer(self):
        window = self.make_window()
        window.current_chat_id = None
        window.core.short_memory.messages = []
        window._render_current_chat()
        self.assertIsNotNone(window.welcome_widget)
        window._on_welcome_suggestion("Write some code")
        self.assertEqual(window.input.toPlainText(), "Write some code")
        window._add_message("user", "Write some code")
        self.assertIsNone(window.welcome_widget)
        window.close()
        window.deleteLater()

    def test_chat_search_filters_visible_history(self):
        window = self.make_window()
        window.chat_list.clear()
        window.chat_list.addItem("Alpha project")
        window.chat_list.addItem("Beta notes")
        window._filter_chat_history("alpha")
        self.assertFalse(window.chat_list.item(0).isHidden())
        self.assertTrue(window.chat_list.item(1).isHidden())
        window._filter_chat_history("")
        self.assertFalse(window.chat_list.item(0).isHidden())
        self.assertFalse(window.chat_list.item(1).isHidden())
        window.close()
        window.deleteLater()

    def test_verification_card_shows_evidence_and_diff(self):
        panel = ActivityTimelineWidget()
        panel.add_event({
            "id": "t3",
            "kind": "tool",
            "label": "Edit file",
            "state": "completed",
            "verification": "confirmed",
            "evidence": "File confirmed on disk: note.txt",
            "diff": "- print('old')\n+ print('new')",
        })
        texts = [label.text() for label in panel.findChildren(QLabel)]
        self.assertIn("✓ verified", texts)
        self.assertIn("File confirmed on disk: note.txt", texts)
        self.assertIn("- print('old')", texts)
        self.assertIn("+ print('new')", texts)
        cards = [
            frame for frame in panel.findChildren(QFrame)
            if "border-radius: 8px" in frame.styleSheet()
        ]
        self.assertTrue(cards)
        panel.deleteLater()


if __name__ == "__main__":
    unittest.main()
