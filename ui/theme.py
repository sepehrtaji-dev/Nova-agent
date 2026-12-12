"""Nova desktop design system.

A restrained graphite palette, platform-aware Qt metrics, and one shared
application stylesheet. Feature widgets should consume these tokens rather
than introducing one-off colours for the same semantic state.
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QProxyStyle, QStyle

UI_FONT_FAMILY = "Segoe UI"

# Matte graphite surfaces. Violet is reserved for focus, selection and active
# work; it is not used as a permanent glow or large saturated background.
BG_MAIN = "#101216"
BG_PANEL = "#15191f"
BG_RAISED = "#1a1f27"
BG_INPUT = "#202630"
BG_HOVER = "#272e38"
BG_SELECTED = "#292633"
BORDER = "#2b323d"

TEXT = "#e7e9ee"
TEXT_MUTED = "#9299a6"
ACCENT = "#a394c7"
ACCENT_HOVER = "#b4a7d4"
ACCENT_SOFT = "#302b3d"
ACCENT_BORDER = "#625777"

SUCCESS = "#8aa994"
WARNING = "#bea77d"
ERROR = "#c18484"


class NovaProxyStyle(QProxyStyle):
    """Preserve the active platform style while normalizing a few UI metrics."""

    _METRICS = {
        QStyle.PM_DefaultFrameWidth: 1,
        QStyle.PM_ButtonMargin: 8,
        QStyle.PM_ScrollBarExtent: 10,
        QStyle.PM_TabBarTabHSpace: 18,
        QStyle.PM_TabBarTabVSpace: 8,
    }

    def __init__(self):
        super().__init__()

    def pixelMetric(self, metric, option=None, widget=None):
        value = self._METRICS.get(metric)
        if value is not None:
            return value
        return super().pixelMetric(metric, option, widget)


def create_palette() -> QPalette:
    palette = QPalette()
    roles = QPalette.ColorRole
    palette.setColor(roles.Window, QColor(BG_MAIN))
    palette.setColor(roles.WindowText, QColor(TEXT))
    palette.setColor(roles.Base, QColor(BG_PANEL))
    palette.setColor(roles.AlternateBase, QColor(BG_RAISED))
    palette.setColor(roles.ToolTipBase, QColor(BG_RAISED))
    palette.setColor(roles.ToolTipText, QColor(TEXT))
    palette.setColor(roles.Text, QColor(TEXT))
    palette.setColor(roles.Button, QColor(BG_RAISED))
    palette.setColor(roles.ButtonText, QColor(TEXT))
    palette.setColor(roles.BrightText, QColor("#ffffff"))
    palette.setColor(roles.Link, QColor(ACCENT_HOVER))
    palette.setColor(roles.Highlight, QColor(ACCENT_SOFT))
    palette.setColor(roles.HighlightedText, QColor(TEXT))
    palette.setColor(roles.PlaceholderText, QColor(TEXT_MUTED))
    palette.setColor(roles.Light, QColor(BG_HOVER))
    palette.setColor(roles.Mid, QColor(BORDER))
    palette.setColor(roles.Dark, QColor(BG_MAIN))
    palette.setColor(roles.Shadow, QColor("#080a0d"))
    return palette


APPLICATION_STYLESHEET = f"""
QMainWindow {{
    background: {BG_MAIN};
    color: {TEXT};
}}
QWidget {{
    color: {TEXT};
    selection-background-color: {ACCENT_SOFT};
    selection-color: {TEXT};
}}
QPushButton, QToolButton {{
    color: {TEXT};
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 6px 10px;
}}
QPushButton:hover, QToolButton:hover {{
    background: {BG_HOVER};
    border-color: {ACCENT_BORDER};
}}
QPushButton:pressed, QToolButton:pressed {{
    background: {BG_INPUT};
}}
QPushButton:disabled, QToolButton:disabled {{
    color: #68717e;
    background: {BG_PANEL};
    border-color: #252b34;
}}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QComboBox {{
    color: {TEXT};
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 7px 9px;
    selection-background-color: {ACCENT_SOFT};
    selection-color: {TEXT};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT_BORDER};
}}
QComboBox::drop-down {{
    width: 26px;
    border: none;
}}
QListWidget, QTreeWidget, QTableWidget {{
    color: {TEXT};
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 7px;
    outline: none;
}}
QListWidget::item, QTreeWidget::item, QTableWidget::item {{
    padding: 6px 8px;
    border-radius: 5px;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{
    background: {BG_HOVER};
}}
QListWidget::item:selected, QTreeWidget::item:selected {{
    color: {TEXT};
    background: {BG_SELECTED};
    border: 1px solid {ACCENT_BORDER};
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    background: {BG_PANEL};
}}
QTabBar::tab {{
    color: {TEXT_MUTED};
    background: transparent;
    border: 1px solid transparent;
    padding: 8px 13px;
}}
QTabBar::tab:selected {{
    color: {TEXT};
    background: {BG_PANEL};
    border-color: {BORDER};
}}
QTabBar::tab:hover:!selected {{
    color: {TEXT};
    background: {BG_HOVER};
}}
QScrollBar:vertical {{
    width: 10px;
    background: transparent;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    min-height: 34px;
    background: #39414d;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: #4a5361;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
    border: none;
}}
QScrollBar:horizontal {{
    height: 10px;
    background: transparent;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    min-width: 34px;
    background: #39414d;
    border-radius: 4px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
    border: none;
}}
QCheckBox {{
    spacing: 9px;
}}
QToolTip {{
    color: {TEXT};
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    padding: 6px 8px;
}}
QMenu {{
    color: {TEXT};
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 5px;
}}
QMenu::item {{
    padding: 8px 24px 8px 12px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    color: {TEXT};
    background: {BG_HOVER};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 5px 7px;
}}
"""


_PROXY_STYLE_INSTANCE: NovaProxyStyle | None = None


def apply_application_theme(app) -> None:
    """Install the shared palette and style once per QApplication instance."""
    global _PROXY_STYLE_INSTANCE
    if app is None:
        return
    if not app.property("_nova_proxy_style_installed"):
        _PROXY_STYLE_INSTANCE = NovaProxyStyle()
        app.setStyle(_PROXY_STYLE_INSTANCE)
        app.setProperty("_nova_proxy_style_installed", True)
    app.setPalette(create_palette())
    app.setStyleSheet(APPLICATION_STYLESHEET)
