"""Nova desktop design system."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QProxyStyle, QStyle

UI_FONT_FAMILY = "Segoe UI"

BG_MAIN = "#0b0e14"
BG_PANEL = "#11151d"
BG_RAISED = "#171c26"
BG_INPUT = "#1d2430"
BG_HOVER = "#232c3a"
BG_SELECTED = "#202938"
BORDER = "#2a3444"

TEXT = "#f2f5fa"
TEXT_MUTED = "#8e99ab"
ACCENT = "#7c9cff"
ACCENT_HOVER = "#a5baff"
ACCENT_SOFT = "#1d2740"
ACCENT_BORDER = "#405584"

SUCCESS = "#6ee7b7"
WARNING = "#fbbf24"
ERROR = "#fb7185"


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
    palette.setColor(roles.Shadow, QColor("#05070a"))
    return palette


APPLICATION_STYLESHEET = f"""
QMainWindow, QDialog, QStackedWidget {{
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
    border-radius: 9px;
    padding: 7px 11px;
}}
QPushButton:hover, QToolButton:hover {{
    background: {BG_HOVER};
    border-color: {ACCENT_BORDER};
}}
QPushButton:pressed, QToolButton:pressed {{
    background: {BG_INPUT};
}}
QPushButton:disabled, QToolButton:disabled {{
    color: #657085;
    background: {BG_PANEL};
    border-color: #252e3b;
}}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QComboBox {{
    color: {TEXT};
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 8px 10px;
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
    border-radius: 10px;
    outline: none;
}}
QListWidget::item, QTreeWidget::item, QTableWidget::item {{
    padding: 7px 9px;
    border-radius: 8px;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{
    background: {BG_HOVER};
}}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{
    color: {TEXT};
    background: {ACCENT_SOFT};
    border: 1px solid {ACCENT_BORDER};
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    background: {BG_PANEL};
    border-radius: 10px;
}}
QTabBar::tab {{
    color: {TEXT_MUTED};
    background: transparent;
    border: 1px solid transparent;
    padding: 9px 14px;
    border-radius: 8px;
}}
QTabBar::tab:selected {{
    color: {TEXT};
    background: {BG_RAISED};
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
    background: #354154;
    border-radius: 5px;
}}
QScrollBar::handle:vertical:hover {{
    background: #465670;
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
    background: #354154;
    border-radius: 5px;
}}
QScrollBar::handle:horizontal:hover {{
    background: #465670;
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
    padding: 7px 9px;
    border-radius: 7px;
}}
QMenu {{
    color: {TEXT};
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 11px;
    padding: 6px;
}}
QMenu::item {{
    padding: 9px 26px 9px 13px;
    border-radius: 7px;
}}
QMenu::item:selected {{
    color: {TEXT};
    background: {BG_HOVER};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 6px 8px;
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
