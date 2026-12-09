"""Regression tests for Nova's shared PySide6 design system."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QStyle

import ui.theme as nova_theme

from ui.theme import (
    ACCENT_SOFT,
    BG_MAIN,
    BG_PANEL,
    BORDER,
    APPLICATION_STYLESHEET,
    NovaProxyStyle,
    apply_application_theme,
)


class NovaThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_application_installs_shared_proxy_style_and_palette(self):
        apply_application_theme(self.app)
        self.assertTrue(self.app.property("_nova_proxy_style_installed"))
        self.assertIsInstance(nova_theme._PROXY_STYLE_INSTANCE, NovaProxyStyle)
        palette = self.app.palette()
        self.assertEqual(palette.color(QPalette.ColorRole.Window).name(), BG_MAIN)
        self.assertEqual(palette.color(QPalette.ColorRole.Base).name(), BG_PANEL)
        self.assertEqual(palette.color(QPalette.ColorRole.Highlight).name(), ACCENT_SOFT)

    def test_proxy_style_uses_consistent_compact_metrics(self):
        apply_application_theme(self.app)
        style = nova_theme._PROXY_STYLE_INSTANCE
        self.assertIsNotNone(style)
        self.assertEqual(style.pixelMetric(QStyle.PM_DefaultFrameWidth), 1)
        self.assertEqual(style.pixelMetric(QStyle.PM_ButtonMargin), 8)
        self.assertEqual(style.pixelMetric(QStyle.PM_ScrollBarExtent), 10)

    def test_stylesheet_uses_one_neutral_surface_system(self):
        self.assertIn(BORDER, APPLICATION_STYLESHEET)
        self.assertIn(BG_PANEL, APPLICATION_STYLESHEET)
        self.assertIn("QMenu::separator", APPLICATION_STYLESHEET)
        self.assertNotIn("qlineargradient", APPLICATION_STYLESHEET.lower())


if __name__ == "__main__":
    unittest.main()
