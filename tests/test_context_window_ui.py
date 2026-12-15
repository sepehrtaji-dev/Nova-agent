"""UI tests for the chat context meter and Settings context control."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest

try:
    from PySide6.QtWidgets import QApplication
except ImportError:
    raise unittest.SkipTest("PySide6 is an optional desktop dependency")

from App import ContextUsageMeter, ModelSettingsDialog


class ContextWindowUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_context_meter_reports_percentage_and_full_state(self):
        meter = ContextUsageMeter()
        meter.set_usage(512, 1024)
        self.assertEqual(meter._percent, 50)
        self.assertFalse(meter._full)
        meter.set_usage(1024, 1024)
        self.assertEqual(meter._percent, 100)
        self.assertTrue(meter._full)

    def test_settings_dialog_persists_context_window_value(self):
        dialog = ModelSettingsDialog(
            {"provider": "local", "context_window_tokens": "32768"}, [],
        )
        self.assertEqual(dialog.context_window_spin.value(), 32768)
        self.assertEqual(dialog.values()["context_window_tokens"], "32768")
        dialog.close()


if __name__ == "__main__":
    unittest.main()
