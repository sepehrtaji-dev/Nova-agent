import json
import math
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime

from config.runtime import load_capability_definitions, load_default_access
from config.model_settings import (
    apply_to_environment,
    load_settings,
    masked_key,
    save_settings,
    summarise as summarise_backend,
)

from integrations.noviqx.settings import (
    is_configured as noviqx_is_configured,
    load_settings as load_noviqx_settings,
    masked_display as noviqx_masked_display,
    save_settings as save_noviqx_settings,
)

from PySide6.QtCore import QObject, QPoint, QPointF, Qt, QTimer, Signal, QSize, QThread, QPropertyAnimation, QEasingCurve, Property, QUrl
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPainterPath, QRadialGradient, QTextCursor, QTextOption, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QTextBrowser,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QWidgetAction,
    QTabBar,
    QTabWidget,
)

from agent.core import NovaCore
from agent.cancellation import GenerationCancelled
from utils.math_parser import format_response_math
from storage.chat_store import ChatStore

from ui.theme import (
    ACCENT,
    ACCENT_BORDER,
    ACCENT_HOVER,
    ACCENT_SOFT,
    BG_HOVER,
    BG_INPUT,
    BG_MAIN,
    BG_PANEL,
    BG_RAISED,
    BG_SELECTED,
    BORDER,
    ERROR,
    SUCCESS,
    TEXT,
    TEXT_MUTED,
    WARNING,
    apply_application_theme,
    UI_FONT_FAMILY,
)

DEFAULT_ACCESS = load_default_access()
CAPABILITY_DEFINITIONS = load_capability_definitions()


def format_bytes(size):
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    if size < 1024 * 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    return f"{size / (1024 * 1024 * 1024):.1f} GB"


def split_markdown_blocks(text):
    source = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = source.split("\n")
    blocks = []
    prose = []
    i = 0

    def flush_prose():
        if prose:
            blocks.append(("prose", "\n".join(prose), ""))
            prose.clear()

    while i < len(lines):
        match = re.match(r"^\s*(`{3}|~{3})([^\n]*)$", lines[i])
        if not match:
            prose.append(lines[i])
            i += 1
            continue
        flush_prose()
        fence = match.group(1)
        language = match.group(2).strip()
        i += 1
        code_lines = []
        while i < len(lines):
            if re.match(rf"^\s*{re.escape(fence)}\s*$", lines[i]):
                i += 1
                break
            code_lines.append(lines[i])
            i += 1
        blocks.append(("code", "\n".join(code_lines), language))

    flush_prose()
    return blocks


def render_markdown_text(text):
    from ui.markdown_renderer import render_markdown
    return render_markdown(format_response_math(str(text or "")))


def nova_logo_path():
    """Return the optional Nova brand asset path."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "nova-logo.png")


def load_nova_logo(size):
    """Load and smoothly scale the user-provided Nova logo asset."""
    path = nova_logo_path()
    if not os.path.isfile(path):
        return QPixmap()
    source = QPixmap(path)
    if source.isNull():
        return QPixmap()
    return source.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def make_avatar(letter="N", size=32):
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QColor(BG_INPUT))
    painter.setPen(Qt.NoPen)
    painter.drawEllipse(0, 0, size, size)
    if letter == "N":
        logo = load_nova_logo(max(16, int(size * 0.70)))
        if not logo.isNull():
            painter.save()
            clip = QPainterPath()
            clip.addEllipse(1, 1, size - 2, size - 2)
            painter.setClipPath(clip)
            painter.drawPixmap(
                (size - logo.width()) // 2,
                (size - logo.height()) // 2,
                logo,
            )
            painter.restore()
        else:
            painter.setPen(QColor(TEXT))
            painter.setFont(QFont("Segoe UI", max(10, size // 2), QFont.Bold))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, letter)
    elif letter == "Y":
        try:
            profile = load_settings()
            avatar_path = str(profile.get("profile_avatar", "") or "")
            if not avatar_path:
                avatar_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "default-user-avatar.svg")
            source = QPixmap(avatar_path)
            if not source.isNull():
                painter.save()
                clip = QPainterPath()
                clip.addEllipse(0, 0, size, size)
                painter.setClipPath(clip)
                scaled = source.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                painter.drawPixmap((size - scaled.width()) // 2, (size - scaled.height()) // 2, scaled)
                painter.restore()
            else:
                painter.setPen(QColor(TEXT))
                painter.setFont(QFont("Segoe UI", max(10, size // 2), QFont.Bold))
                painter.drawText(pixmap.rect(), Qt.AlignCenter, letter)
        except Exception:
            painter.setPen(QColor(TEXT))
            painter.setFont(QFont("Segoe UI", max(10, size // 2), QFont.Bold))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, letter)
    else:
        painter.setPen(QColor(TEXT))
        painter.setFont(QFont("Segoe UI", max(10, size // 2), QFont.Bold))
        painter.drawText(pixmap.rect(), Qt.AlignCenter, letter)
    painter.end()
    return pixmap


def make_icon(kind, color=TEXT_MUTED, size=20, width=1.8):
    scale = 2
    s = size * scale
    c = s / 2
    pixmap = QPixmap(s, s)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color), width * scale)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    def line(x1, y1, x2, y2):
        painter.drawLine(QPointF(x1 * s, y1 * s), QPointF(x2 * s, y2 * s))

    if kind == "plus":
        line(0.5, 0.25, 0.5, 0.75)
        line(0.25, 0.5, 0.75, 0.5)
    elif kind == "arrow_up":
        line(0.5, 0.78, 0.5, 0.24)
        line(0.5, 0.24, 0.27, 0.47)
        line(0.5, 0.24, 0.73, 0.47)
    elif kind == "chevron_down":
        line(0.3, 0.4, 0.5, 0.62)
        line(0.5, 0.62, 0.7, 0.4)
    elif kind == "globe":
        r = s * 0.36
        painter.drawEllipse(QPointF(c, c), r, r)
        painter.drawEllipse(QPointF(c, c), r * 0.45, r)
        line(0.5 - 0.36, 0.5, 0.5 + 0.36, 0.5)
    elif kind == "settings":
        r = s * 0.2
        painter.drawEllipse(QPointF(c, c), r, r)
        painter.drawEllipse(QPointF(c, c), r * 2, r * 2)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return QIcon(pixmap)


class CodeBlock(QFrame):
    def __init__(self, code, language="", parent=None):
        super().__init__(parent)
        self.setObjectName("codeBlock")
        self.setStyleSheet(
            f"QFrame#codeBlock {{ background: {BG_PANEL}; border: 1px solid {BORDER}; border-radius: 11px; }}"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QWidget(self)
        header.setStyleSheet(f"background: {BG_INPUT}; border: none; border-top-left-radius: 10px; border-top-right-radius: 10px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(13, 6, 9, 6)
        header_layout.setSpacing(8)
        label = QLabel(language or "CODE")
        label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 650; letter-spacing: .5px; background: transparent;")
        header_layout.addWidget(label)
        header_layout.addStretch(1)
        copy_button = QToolButton(header)
        copy_button.setObjectName("copyCodeButton")
        copy_button.setText("Copy")
        copy_button.setCursor(Qt.PointingHandCursor)
        copy_button.setToolTip("Copy code")
        copy_button.setStyleSheet(f"QToolButton {{ color: {TEXT_MUTED}; background: transparent; border: 1px solid {BORDER}; border-radius: 6px; padding: 3px 8px; font-size: 10px; }} QToolButton:hover {{ color: {TEXT}; background: {BG_PANEL}; border-color: {ACCENT}; }}")
        copy_button.clicked.connect(lambda: QApplication.clipboard().setText(str(code)))
        header_layout.addWidget(copy_button)
        outer.addWidget(header)

        editor = QPlainTextEdit()
        editor.setObjectName("codeBlockEditor")
        editor.setStyleSheet(f"QPlainTextEdit {{ background: transparent; color: {TEXT}; border: none; padding: 14px; selection-background-color: {ACCENT_SOFT}; }}")
        editor.setReadOnly(True)
        editor.setPlainText(code)
        editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        editor.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        editor.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        font = QFont("Cascadia Code")
        if font.family() != "Cascadia Code": font = QFont("Consolas")
        font.setPointSize(11)
        editor.setFont(font)
        line_count = max(1, code.count("\n") + 1)
        line_height = max(20, font.pointSize() + 10)
        editor.setFixedHeight(min(520, max(64, line_count * line_height + 24)))
        outer.addWidget(editor)


class MarkdownLabel(QTextBrowser):
    def __init__(self, text, font_size=16, parent=None):
        super().__init__(parent)
        # Never let QTextBrowser dispatch model/web-provided hrefs directly.
        # All clickable links pass through the strict scheme/host gate below.
        self.setOpenExternalLinks(False)
        self.setOpenLinks(False)
        self.anchorClicked.connect(self._open_safe_link)
        self.setFrameShape(QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet(f"QTextBrowser {{ background: transparent; border: none; color: {TEXT}; }}")
        self.document().setDocumentMargin(0)
        text_option = QTextOption()
        text_option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.document().setDefaultTextOption(text_option)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        # QTextBrowser can otherwise retain a non-zero minimum width from its
        # pre-layout size hint, which makes the chat row wider than the viewport.
        self.setMinimumWidth(0)
        self._font_size = max(17, int(font_size))

        body_style = f"""
        body {{ font-family: 'Segoe UI', sans-serif; font-size: {max(17, int(font_size))}px; color: {TEXT}; line-height: 1.68; }}
        h1, h2, h3, h4 {{ color: {TEXT}; margin: 22px 0 10px 0; font-weight: 700; }}
        h1 {{ font-size: 27px; }} h2 {{ font-size: 23px; }} h3 {{ font-size: 20px; }} h4 {{ font-size: 18px; }}
        strong {{ color: {TEXT}; font-weight: 700; }}
        em {{ color: {ACCENT_HOVER}; }}
        code {{ background: {BG_INPUT}; color: {ACCENT_HOVER}; padding: 3px 6px; border: 1px solid {BORDER}; border-radius: 5px; font-family: 'Cascadia Code', monospace; font-size: .92em; }}
        a {{ color: {ACCENT_HOVER}; text-decoration: none; }}
        p {{ margin: 8px 0 15px 0; white-space: normal; }}
        li {{ margin: 5px 0; padding-left: 3px; }}
        td, th {{ vertical-align: top; }}
        pre {{ white-space: pre-wrap; word-wrap: break-word; }}
        ul, ol {{ margin: 10px 0 16px 0; padding-left: 25px; }}
        blockquote {{ color: {TEXT_MUTED}; border-left: 3px solid {ACCENT}; background: {BG_PANEL}; margin: 12px 0; padding: 10px 15px; border-radius: 0 8px 8px 0; }}
        table {{ border-collapse: collapse; margin: 14px 0 20px 0; }}
        th, td {{ border: 1px solid {BORDER}; padding: 10px 13px; }}
        th {{ background: {BG_INPUT}; font-weight: 600; }}
        pre {{ background: {BG_INPUT}; padding: 14px; border: 1px solid {BORDER}; border-radius: 9px; }}
        hr {{ border: none; border-top: 1px solid {BORDER}; margin: 22px 0; }}
        """
        self.document().setDefaultStyleSheet(body_style)
        self.setHtml(text)

        self._last_document_width = 0
        self._height_update_pending = False
        self.document().contentsChanged.connect(self._schedule_height_update)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.update_height()

    @staticmethod
    def _is_safe_external_url(url):
        """Allow only absolute HTTP(S) links; reject local and active-content schemes."""
        if not isinstance(url, QUrl) or not url.isValid():
            return False
        if url.scheme().casefold() not in {"http", "https"}:
            return False
        if not url.host().strip() or url.userInfo():
            return False
        return True

    def _open_safe_link(self, url):
        if not self._is_safe_external_url(url):
            return False
        return QDesktopServices.openUrl(url)

    def _schedule_height_update(self):
        if self._height_update_pending:
            return
        self._height_update_pending = True
        QTimer.singleShot(0, self.update_height)

    def update_height(self):
        self._height_update_pending = False
        width = max(1, self.viewport().width())
        self.document().setTextWidth(width)
        document_size = self.document().documentLayout().documentSize()
        self._last_document_width = width
        # QTextDocument's reported height can be a little tighter than the
        # QTextBrowser viewport's actual font rasterization (notably for
        # descenders and larger assistant fonts). Keep a small, font-aware
        # bottom safety area so the final line is never painted into the clip.
        vertical_safety = max(14, int(math.ceil(self._font_size * 0.75)))
        height = int(math.ceil(document_size.height()) + vertical_safety)
        self.setFixedHeight(max(32, height))
        self.updateGeometry()
        parent_layout = self.parentWidget().layout() if self.parentWidget() else None
        if parent_layout is not None:
            parent_layout.invalidate()

    def showEvent(self, event):
        super().showEvent(event)
        # The first queued measurement may run before QScrollArea finishes
        # assigning the chat viewport width. Re-measure once the label is shown.
        self._schedule_height_update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = max(1, self.viewport().width())
        if width != self._last_document_width:
            self._schedule_height_update()

    def wheelEvent(self, event):
        # This browser is sized to its full document height and has no
        # internal scrollbar. Let the enclosing chat QScrollArea handle
        # mouse-wheel input instead of swallowing it here.
        event.ignore()


def add_markdown_content(layout, text, font_size=14, incremental=False, on_block=None):
    blocks = [
        (kind, value, language)
        for kind, value, language in split_markdown_blocks(text)
        if kind == "code" or value.strip()
    ]
    if not blocks:
        return

    def _emit(index):
        kind, value, language = blocks[index]
        if kind == "code":
            layout.addWidget(CodeBlock(value, language))
        else:
            html = render_markdown_text(value)
            layout.addWidget(MarkdownLabel(html, font_size=font_size))
        if callable(on_block):
            on_block()

    if not incremental:
        for index in range(len(blocks)):
            _emit(index)
        return
    # Incremental: render the first block now (so the bubble is not empty) and
    # defer the rest in short time slices. A large response no longer builds
    # one giant QTextDocument layout synchronously on the UI thread, and no
    # fixed one-block-per-tick schedule floods the event loop on long replies.
    _emit(0)

    def _rest(index=1):
        if index >= len(blocks):
            return
        slice_start = time.monotonic()
        while index < len(blocks) and time.monotonic() - slice_start < 0.012:
            _emit(index)
            index += 1
        if index < len(blocks):
            QTimer.singleShot(0, lambda: _rest(index))

    QTimer.singleShot(0, _rest)


class TaskPlanWidget(QFrame):
    """Compact task ledger; checkmarks reflect planner execution state."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("taskPlan")
        self.setStyleSheet(f"QFrame#taskPlan {{ background: {BG_PANEL}; border: 1px solid {BORDER}; border-radius: 8px; }}")
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(12, 9, 12, 10)
        self._root.setSpacing(6)
        header = QHBoxLayout()
        title = QLabel("TASK PLAN")
        title.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px; border: none;")
        header.addWidget(title)
        header.addStretch(1)
        self._progress = QLabel("0 / 0")
        self._progress.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 700; border: none;")
        header.addWidget(self._progress)
        self._root.addLayout(header)
        self._steps = QVBoxLayout()
        self._steps.setContentsMargins(0, 0, 0, 0)
        self._steps.setSpacing(5)
        self._root.addLayout(self._steps)

    def set_plan(self, plan):
        while self._steps.count():
            item = self._steps.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        steps = plan.get("steps", []) if isinstance(plan, dict) else []
        steps = [step for step in steps if isinstance(step, dict)]
        completed = sum(
            str(step.get("status", "pending") or "pending").casefold()
            in {"completed", "complete", "done", "verified"}
            for step in steps
        )
        for index, step in enumerate(steps, 1):
            status = str(step.get("status", "pending") or "pending").casefold()
            done = status in {"completed", "complete", "done", "verified"}
            failed = status in {"failed", "error"}
            running = status in {"running", "in_progress", "in progress"}
            # Checkbox style: every task the model creates is shown with a box
            # that gets ticked when the step is completed.
            marker = "☑" if done else "☒" if failed else "◉" if running else "☐"
            color = SUCCESS if done else ERROR if failed else ACCENT if running else TEXT_MUTED
            title = str(step.get("description") or step.get("action") or step.get("tool") or f"Step {index}")
            label = QLabel(f"{marker}  {title}")
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            label.setStyleSheet(f"color: {color if done or failed or running else TEXT}; font-size: 11px; border: none; background: transparent;")
            self._steps.addWidget(label)
        self._progress.setText(f"{completed} / {len(steps)} completed")
        self.setVisible(bool(steps))


class ActivityTimelineWidget(QFrame):
    """Visible, ordered lifecycle trace for the current agent turn."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("activityTimeline")
        self.setStyleSheet(
            f"QFrame#activityTimeline {{ background: {BG_PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}"
        )
        self._entries = []
        self._by_id = {}
        self._active_phase_id = None
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(12, 9, 12, 10)
        self._root.setSpacing(7)
        header = QHBoxLayout()
        title = QLabel("ACTIVITY")
        title.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px; border: none;"
        )
        header.addWidget(title)
        header.addStretch(1)
        self._state = QLabel("RUNNING")
        self._state.setStyleSheet(
            f"color: {ACCENT}; font-size: 9px; font-weight: 750; border: none;"
        )
        header.addWidget(self._state)
        self._root.addLayout(header)
        self._rows = QVBoxLayout()
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(5)
        self._root.addLayout(self._rows)
        self.setVisible(False)

    def add_phase(self, label, event_id=None):
        self.add_event({
            "kind": "phase",
            "id": event_id or ("phase-" + uuid.uuid4().hex),
            "label": str(label or "Working"),
            "state": "running",
        })

    def add_event(self, event):
        if not isinstance(event, dict):
            return
        kind = str(event.get("kind") or "tool")
        event_id = str(event.get("id") or uuid.uuid4().hex)
        state = str(event.get("state") or "running").casefold()
        label = str(event.get("label") or event.get("tool") or "Working")[:100]
        detail = str(event.get("detail") or "")[:140]

        if kind == "phase":
            current = self._by_id.get(self._active_phase_id)
            if current and current.get("state") == "running":
                if current.get("label") == label:
                    return
                current["state"] = "completed"
            self._active_phase_id = event_id
        elif state == "running":
            current = self._by_id.get(self._active_phase_id)
            if current and current.get("state") == "running":
                current["state"] = "completed"
            self._active_phase_id = None

        entry = self._by_id.get(event_id)
        if entry is None:
            entry = {
                "id": event_id,
                "kind": kind,
                "label": label,
                "detail": detail,
                "state": state,
                "verification": str(event.get("verification") or ""),
                "evidence": str(event.get("evidence") or "")[:400],
                "diff": str(event.get("diff") or "")[:1200],
            }
            self._entries.append(entry)
            self._by_id[event_id] = entry
        else:
            entry.update({
                "label": label or entry.get("label", ""),
                "detail": detail or entry.get("detail", ""),
                "state": state,
                "verification": str(event.get("verification") or entry.get("verification") or ""),
                "evidence": str(event.get("evidence") or entry.get("evidence") or "")[:400],
                "diff": str(event.get("diff") or entry.get("diff") or "")[:1200],
            })
        # Keep the live trace bounded for very long agent sessions.
        while len(self._entries) > 16:
            removed = self._entries.pop(0)
            self._by_id.pop(removed["id"], None)
        self._render_rows()

    def finish(self, final_state="completed"):
        if self._state.text() in {"FAILED", "STOPPED"} and final_state == "completed":
            return
        for entry in self._entries:
            if entry.get("state") == "running":
                entry["state"] = final_state
        self._active_phase_id = None
        self._state.setText(
            "FAILED" if final_state == "failed"
            else "STOPPED" if final_state == "cancelled"
            else "COMPLETED"
        )
        self._state.setStyleSheet(
            f"color: {ERROR if final_state == 'failed' else TEXT_MUTED}; font-size: 9px; font-weight: 750; border: none;"
        )
        self._render_rows()

    def _render_rows(self):
        while self._rows.count():
            item = self._rows.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for entry in self._entries:
            state = entry.get("state", "running")
            marker = "✓" if state == "completed" else "!" if state in {"failed", "error"} else "◌"
            color = SUCCESS if state == "completed" else ERROR if state in {"failed", "error"} else ACCENT
            verification = str(entry.get("verification") or "").casefold()
            if verification:
                self._rows.addWidget(self._build_verification_card(entry, marker, color, verification))
            else:
                self._rows.addWidget(self._build_plain_row(entry, marker, color))
        self.setVisible(bool(self._entries))

    def _build_plain_row(self, entry, marker, color):
        row = QWidget(self)
        row.setAttribute(Qt.WA_TranslucentBackground, True)
        row.setStyleSheet("background: transparent; border: none;")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)
        icon = QLabel(marker)
        icon.setFixedWidth(13)
        icon.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        icon.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 800; border: none;")
        row_layout.addWidget(icon)
        text_column = QVBoxLayout()
        text_column.setContentsMargins(0, 0, 0, 0)
        text_column.setSpacing(1)
        label = QLabel(entry.get("label", "Working"))
        label.setTextFormat(Qt.PlainText)
        label.setStyleSheet(f"color: {TEXT}; font-size: 11px; font-weight: 650; border: none;")
        text_column.addWidget(label)
        detail_text = entry.get("detail", "")
        if detail_text:
            detail = QLabel(detail_text)
            detail.setTextFormat(Qt.PlainText)
            detail.setWordWrap(True)
            detail.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; border: none;")
            text_column.addWidget(detail)
        row_layout.addLayout(text_column, 1)
        return row

    def _build_verification_card(self, entry, marker, color, verification):
        card = QFrame(self)
        card.setStyleSheet(
            f"QFrame {{ background: {BG_RAISED}; border: 1px solid {BORDER}; border-radius: 8px; }}"
        )
        outer = QVBoxLayout(card)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(4)
        header = QHBoxLayout()
        header.setSpacing(8)
        icon = QLabel(marker)
        icon.setFixedWidth(13)
        icon.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        icon.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 800; border: none;")
        header.addWidget(icon)
        label = QLabel(entry.get("label", "Working"))
        label.setTextFormat(Qt.PlainText)
        label.setStyleSheet(f"color: {TEXT}; font-size: 11px; font-weight: 650; border: none;")
        header.addWidget(label)
        header.addStretch()
        badge_text, badge_color = {
            "confirmed": ("✓ verified", SUCCESS),
            "failed": ("✗ failed", ERROR),
        }.get(verification, ("◇ unverified", TEXT_MUTED))
        badge = QLabel(badge_text)
        badge.setStyleSheet(f"color: {badge_color}; font-size: 10px; font-weight: 650; border: none;")
        header.addWidget(badge)
        outer.addLayout(header)
        detail_text = entry.get("detail", "")
        if detail_text:
            detail = QLabel(detail_text)
            detail.setTextFormat(Qt.PlainText)
            detail.setWordWrap(True)
            detail.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; border: none;")
            outer.addWidget(detail)
        evidence = str(entry.get("evidence") or "")
        if evidence:
            evidence_label = QLabel(evidence)
            evidence_label.setTextFormat(Qt.PlainText)
            evidence_label.setWordWrap(True)
            evidence_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; border: none;")
            outer.addWidget(evidence_label)
        diff_text = str(entry.get("diff") or "")
        if diff_text:
            diff_box = QVBoxLayout()
            diff_box.setContentsMargins(0, 2, 0, 0)
            diff_box.setSpacing(1)
            for line in diff_text.splitlines():
                if not line.strip():
                    continue
                line_label = QLabel(line)
                line_label.setTextFormat(Qt.PlainText)
                if line.startswith("-"):
                    line_color = ERROR
                elif line.startswith("+"):
                    line_color = SUCCESS
                else:
                    line_color = TEXT_MUTED
                line_label.setStyleSheet(
                    f"color: {line_color}; font-size: 10px; font-family: monospace; border: none;"
                )
                diff_box.addWidget(line_label)
            outer.addLayout(diff_box)
        return card


class ModelDiscoveryWorker(QThread):
    """Discover Ollama models without blocking the GUI event loop."""
    models_ready = Signal(list)
    discovery_failed = Signal(str)

    def run(self):
        try:
            import ollama
            data = ollama.Client(timeout=3).list()
            items = data.get("models", []) if isinstance(data, dict) else getattr(data, "models", [])
            names = []
            for item in items or []:
                if isinstance(item, dict):
                    name = item.get("model") or item.get("name")
                else:
                    name = getattr(item, "model", None) or getattr(item, "name", None)
                if name:
                    names.append(str(name).strip())
            self.models_ready.emit(sorted(set(filter(None, names)), key=str.casefold))
        except Exception as exc:
            self.discovery_failed.emit(f"{type(exc).__name__}: {exc}")


class RemoteModelDiscoveryWorker(QThread):
    """Fetch model catalogs from explicitly configured remote profiles."""
    catalogs_ready = Signal(dict)

    def __init__(self, profiles, parent=None):
        super().__init__(parent)
        self.profiles = [dict(item) for item in (profiles or []) if isinstance(item, dict)]

    def run(self):
        import urllib.request
        catalogs = {}
        for profile in self.profiles:
            profile_id = str(profile.get("id", "") or "")
            base_url = str(profile.get("base_url", "") or "").strip().rstrip("/")
            api_key = str(profile.get("api_key", "") or "").strip()
            provider = str(profile.get("provider", "openai") or "openai").casefold()
            if not profile_id or not base_url or not api_key:
                continue
            if provider == "anthropic":
                endpoint_base = base_url if base_url.endswith("/v1") else base_url + "/v1"
                endpoint = endpoint_base + "/models?limit=1000"
                headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Accept": "application/json",
                }
            else:
                endpoint_base = base_url if base_url.endswith("/v1") else base_url + "/v1"
                endpoint = endpoint_base + "/models"
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                }
            try:
                request = urllib.request.Request(endpoint, headers=headers, method="GET")
                with urllib.request.urlopen(request, timeout=4) as response:
                    payload = json.loads(response.read().decode("utf-8", "replace"))
                entries = payload.get("data", []) if isinstance(payload, dict) else []
                models = sorted({
                    str(item.get("id")).strip()
                    for item in entries
                    if isinstance(item, dict) and item.get("id")
                }, key=str.casefold)
                if models:
                    catalogs[profile_id] = models
            except Exception:
                # Some compatible endpoints intentionally do not expose /models.
                # The saved profile model remains available as a fallback.
                continue
        self.catalogs_ready.emit(catalogs)


class ModelCapabilityWorker(QThread):
    capabilities_ready = Signal(object, object)

    def __init__(self, core, parent=None):
        super().__init__(parent)
        self.core = core

    def run(self):
        import urllib.request

        capabilities = {
            "supports_thinking": False,
            "effort_levels": (),
            "supports_effort": False,
            "default_effort": None,
            "can_disable_thinking": True,
            "summary_channel": False,
            "source": "model-capabilities-unverified",
        }
        try:
            from model.capabilities import (
                anthropic_model_capabilities,
                openai_compatible_model_capabilities,
            )
            wrapped = getattr(self.core, "brain", None)
            brain = getattr(wrapped, "brain", wrapped)
            model = str(getattr(brain, "model", "") or "").strip()
            backend_name = type(brain).__name__

            if backend_name == "OllamaBrain":
                getter = getattr(brain, "get_model_capabilities", None)
                capabilities = getter() if callable(getter) else {
                    **capabilities,
                    "probe_error": "Ollama capability reader is unavailable",
                }
            elif backend_name == "AnthropicBrain":
                capabilities = anthropic_model_capabilities(model)
            elif backend_name == "OpenAICompatibleBrain":
                supported_parameters = []
                base_url = str(getattr(brain, "base_url", "") or "").strip().rstrip("/")
                api_key = str(getattr(brain, "api_key", "") or "").strip()
                if base_url and api_key:
                    endpoint_base = base_url if base_url.endswith("/v1") else base_url + "/v1"
                    request = urllib.request.Request(
                        endpoint_base + "/models",
                        headers={
                            "Authorization": "Bearer " + api_key,
                            "Accept": "application/json",
                            "User-Agent": "NovaAgent/2.4",
                        },
                        method="GET",
                    )
                    with urllib.request.urlopen(request, timeout=4.0) as response:
                        payload = json.loads(response.read().decode("utf-8", "replace"))
                    entries = payload.get("data", []) if isinstance(payload, dict) else []
                    if not isinstance(entries, list) and isinstance(payload, dict):
                        entries = payload.get("models", [])
                    wanted = model.casefold()
                    for entry in entries if isinstance(entries, list) else []:
                        if not isinstance(entry, dict):
                            continue
                        entry_id = str(entry.get("id") or entry.get("name") or "").strip()
                        if entry_id.casefold() == wanted:
                            values = entry.get("supported_parameters", [])
                            if isinstance(values, list):
                                supported_parameters = values
                            break
                capabilities = openai_compatible_model_capabilities(
                    model,
                    supported_parameters=supported_parameters,
                    base_url=base_url,
                )
        except Exception as exc:
            capabilities["probe_error"] = f"{type(exc).__name__}: {exc}"
        self.capabilities_ready.emit(self.core, capabilities)


class AgentWorker(QThread):
    """Run one agent turn outside the GUI thread with cooperative cancellation.

    Token callbacks can arrive hundreds of times per second. Coalesce them on
    the worker thread before crossing the Qt queued-signal boundary, otherwise
    the GUI event queue and QTextDocument layout work can fall behind generation.
    """
    status = Signal(str)
    subagent_approval_requested = Signal(object, str, str, object)
    completed = Signal(str)
    title_generated = Signal(str, str)
    failed = Signal(str)
    cancelled = Signal()
    _DELTA_PREFIXES = ("MODEL_ANSWER_DELTA:", "MODEL_THOUGHT_DELTA:")

    def __init__(self, core, message, parent=None, generate_title=False, chat_id=None):
        super().__init__(parent)
        self.core = core
        self.message = message
        self.generate_title = bool(generate_title)
        self.chat_id = str(chat_id or "")
        self.cancel_event = threading.Event()
        self._pending_deltas = []
        self._last_delta_flush = 0.0
        self._delta_interval = 1.0 / 30.0
        self._approval_lock = threading.Lock()
        self._pending_approvals = {}

    def request_stop(self):
        self.cancel_event.set()
        with self._approval_lock:
            pending = list(self._pending_approvals.values())
        for request in pending:
            request["response"] = {"approved": False, "capabilities": []}
            request["event"].set()

    def request_subagent_approval(self, task, capabilities):
        """Pause the worker until the GUI explicitly approves or denies delegation."""
        request_id = uuid.uuid4().hex
        request = {"event": threading.Event(), "response": None}
        with self._approval_lock:
            self._pending_approvals[request_id] = request
        self.subagent_approval_requested.emit(
            self, request_id, str(task or "")[:1200], list(capabilities or [])
        )
        deadline = time.monotonic() + 120.0
        while not request["event"].wait(0.1):
            if self.cancel_event.is_set() or time.monotonic() >= deadline:
                self.resolve_subagent_approval(request_id, False, [])
        with self._approval_lock:
            self._pending_approvals.pop(request_id, None)
        return request["response"] or {"approved": False, "capabilities": []}

    def resolve_subagent_approval(self, request_id, approved, capabilities=None):
        """Resolve one pending GUI approval request from the main thread."""
        with self._approval_lock:
            request = self._pending_approvals.get(str(request_id))
            if request is None:
                return False
            request["response"] = {
                "approved": bool(approved),
                "capabilities": list(capabilities or []) if approved else [],
            }
            request["event"].set()
            return True

    def _flush_deltas(self):
        pending, self._pending_deltas = self._pending_deltas, []
        self._last_delta_flush = time.monotonic()
        current_prefix = None
        current_values = []
        for prefix, value in pending:
            if current_prefix is not None and prefix != current_prefix:
                self.status.emit(current_prefix + "".join(current_values))
                current_values = []
            current_prefix = prefix
            current_values.append(value)
        if current_prefix is not None:
            self.status.emit(current_prefix + "".join(current_values))

    def _queue_status(self, message):
        message = str(message)
        for prefix in self._DELTA_PREFIXES:
            if message.startswith(prefix):
                value = message[len(prefix):]
                if value:
                    self._pending_deltas.append((prefix, value))
                if time.monotonic() - self._last_delta_flush >= self._delta_interval:
                    self._flush_deltas()
                return
        self._flush_deltas()
        self.status.emit(message)

    def run(self):
        self.core.cancel_event = self.cancel_event
        self.core.status_callback = self._queue_status
        self.core.subagent_approval_callback = self.request_subagent_approval
        try:
            result = self.core.ask(self.message)
            self._flush_deltas()
            if self.cancel_event.is_set():
                self.cancelled.emit()
            else:
                # Finish title work before announcing completion. The UI may
                # enable the next turn as soon as completed is delivered, and
                # sharing this Core/brain with a title request after that point
                # would allow concurrent model calls on the same instance.
                if self.generate_title and self.chat_id:
                    title = ""
                    try:
                        title = self.core.brain.generate(
                            "Create a concise title for this conversation. "
                            "Use the same language as the user's message. "
                            "Return only the title, without quotes or explanation, "
                            "in at most 6 words.\n\n"
                            f"User's first message:\n{self.message[:1200]}",
                            system_prompt=(
                                "You generate short, accurate chat titles. "
                                "Do not answer the user's request; only name the conversation."
                            ),
                        )
                        title = " ".join(str(title or "").strip().strip(chr(34) + chr(39) + chr(96)).split())
                        title = re.sub(r"^(title|عنوان)\s*[:：-]\s*", "", title, flags=re.IGNORECASE)
                        title = title[:64].strip()
                    except Exception:
                        # Keep a usable title even when the optional title
                        # request fails; never leave a successfully-created
                        # chat permanently named "New chat".
                        title = ""
                    if not title:
                        title = " ".join(str(self.message or "").splitlines()[0].split())[:64].strip()
                    if title:
                        self.title_generated.emit(self.chat_id, title)
                self.completed.emit(str(result))
        except GenerationCancelled:
            self._flush_deltas()
            self.cancelled.emit()
        except Exception as exc:
            self._flush_deltas()
            if self.cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if getattr(self.core, "cancel_event", None) is self.cancel_event:
                self.core.cancel_event = None
                self.core.status_callback = None
            if getattr(self.core, "subagent_approval_callback", None) == self.request_subagent_approval:
                self.core.subagent_approval_callback = None


class StreamingMessageWidget(QFrame):
    """Plain-text assistant draft updated as model deltas arrive."""
    def __init__(self, font_size=18, parent=None):
        super().__init__(parent)
        self.setObjectName("streamingMessage")
        self.setStyleSheet("QFrame#streamingMessage { background: transparent; border: none; }")
        layout = QHBoxLayout(self)
        # Keep the assistant identity visually separated from the activity card above it.
        layout.setContentsMargins(0, 16, 0, 29)
        layout.setSpacing(17)
        avatar = QLabel()
        avatar.setFixedSize(34, 34)
        avatar.setPixmap(make_avatar("N", 34))
        avatar.setAlignment(Qt.AlignTop)
        avatar.setStyleSheet("border: none; background: transparent;")
        layout.addWidget(avatar, 0, Qt.AlignTop)
        body = QVBoxLayout()
        name = QLabel("Nova")
        name.setStyleSheet(f"color: {TEXT}; font-size: 14px; font-weight: 700; border: none; background: transparent;")
        body.addWidget(name)
        self.editor = QPlainTextEdit()
        self.editor.setReadOnly(True)
        self.editor.setFrameShape(QFrame.NoFrame)
        self.editor.setStyleSheet(f"QPlainTextEdit {{ background: transparent; border: none; color: {TEXT}; font-size: {int(font_size)}px; padding: 0; }}")
        self.editor.setMinimumHeight(28)
        body.addWidget(self.editor)
        layout.addLayout(body, 1)

    def append_delta(self, delta):
        if not delta:
            return
        editor = self.editor
        bar = editor.verticalScrollBar()
        # Mirror ThinkingPanel: follow the stream only while the reader is at
        # the bottom. When they scrolled up, insert through a standalone
        # document cursor so the viewport is not pulled to the end on every
        # token.
        at_bottom = bar.maximum() - bar.value() <= max(bar.singleStep(), 1)
        if at_bottom:
            editor.moveCursor(editor.textCursor().MoveOperation.End)
            editor.insertPlainText(str(delta))
            # setValue(maximum) is cheaper than ensureCursorVisible() (no
            # extra cursor geometry work) and is all that is needed to keep
            # the tail in view while following the stream.
            bar.setValue(bar.maximum())
        else:
            cursor = QTextCursor(editor.document())
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(str(delta))

    def clear(self):
        self.editor.clear()


class ComposerEdit(QPlainTextEdit):
    submitted = Signal()
    focus_changed = Signal(bool)
    MAX_HEIGHT = 200

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.setFrameShape(QFrame.NoFrame)
        self.setStyleSheet(f"QPlainTextEdit {{ background: transparent; border: none; padding: 4px; font-size: 14px; color: {TEXT}; selection-background-color: {BG_INPUT}; }}")
        self.textChanged.connect(self.fit_height)

    def fit_height(self):
        lines = max(1, int(round(self.document().size().height())))
        margins = int(self.document().documentMargin() * 2)
        wanted = lines * self.fontMetrics().lineSpacing() + margins + 8
        self.setFixedHeight(max(38, min(self.MAX_HEIGHT, wanted)))
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarAsNeeded if wanted > self.MAX_HEIGHT else Qt.ScrollBarAlwaysOff
        )

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event):
        self.focus_changed.emit(True)
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.focus_changed.emit(False)
        super().focusOutEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_height()


class ContextUsageMeter(QToolButton):
    """Compact circular indicator for the active chat's prompt-token budget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._used = 0
        self._limit = 1
        self._percent = 0
        self._full = False
        self.setFixedSize(38, 38)
        self.setCursor(Qt.PointingHandCursor)
        self.setAutoRaise(True)
        self.setToolTip("Estimated context usage")
        self.clicked.connect(self._show_details)

    def set_usage(self, used, limit):
        self._used = max(0, int(used or 0))
        self._limit = max(1, int(limit or 1))
        self._percent = min(100, int(round(self._used * 100 / self._limit)))
        self._full = self._used >= self._limit
        remaining = max(0, self._limit - self._used)
        self.setToolTip(
            f"Context prompt budget: {self._used:,} / {self._limit:,} tokens "
            f"({self._percent}%). {remaining:,} tokens remaining."
        )
        self.update()

    def _show_details(self):
        remaining = max(0, self._limit - self._used)
        state = "Full — start a new chat to continue." if self._full else "Available"
        QMessageBox.information(
            self.window(), "Context window",
            f"Estimated prompt usage: {self._used:,} tokens\n"
            f"Usable prompt budget: {self._limit:,} tokens\n"
            f"Remaining: {remaining:,} tokens\n\n{state}",
        )

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        ring = self.rect().adjusted(5, 5, -5, -5)
        track = QPen(QColor(BORDER), 3, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(track)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(ring)
        color = ERROR if self._percent >= 90 else WARNING if self._percent >= 70 else ACCENT
        arc = QPen(QColor(color), 3, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(arc)
        painter.drawArc(ring, 90 * 16, -int(360 * 16 * self._percent / 100))
        painter.setPen(QColor(TEXT))
        painter.drawText(self.rect(), Qt.AlignCenter, str(self._percent))


class _PulseDot(QWidget):
    """Painted indicator dot for the Thinking panel.

    The previous indicator animated by rebuilding its Qt stylesheet on every
    tick (a CSS reparse plus a repaint, several times a second). That work
    piled onto the same UI thread that streams reasoning tokens and made the
    panel feel frozen during long generations. This widget repaints cheaply
    from a numeric phase property instead — ``update()`` is coalesced by Qt
    and never reparses a stylesheet.
    """

    _COLORS = (ACCENT, ACCENT_HOVER, ACCENT, ACCENT_HOVER)
    _RADII = (4, 5, 6, 5)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._phase = 0
        self._finished = False
        self.setFixedSize(14, 14)

    def set_phase(self, phase):
        self._phase = int(phase) % len(self._COLORS)
        self.update()

    def set_finished(self, finished):
        self._finished = bool(finished)
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        center = QPointF(rect.width() / 2, rect.height() / 2)
        if self._finished:
            pen = QPen(QColor(TEXT_MUTED))
            pen.setWidth(1)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(center, 4, 4)
            return
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(self._COLORS[self._phase]))
        radius = self._RADII[self._phase]
        painter.drawEllipse(center, radius, radius)


class ThinkingPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("thinkingPanel")
        # Using QFrame#thinkingPanel prevents the border from applying to internal labels
        self.setStyleSheet(f"QFrame#thinkingPanel {{ background: {BG_PANEL}; border: 1px solid {BORDER}; border-radius: 8px; }}")
        self._started = datetime.now()
        self._finished = False
        self._has_content = False
        self._expanded = True
        self._pulse_phase = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        self._indicator = _PulseDot()
        header.addWidget(self._indicator)

        self._title = QLabel("Thinking")
        self._title.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; font-weight: 600; border: none; background: transparent;")
        header.addWidget(self._title)

        self._clock = QLabel("0s")
        self._clock.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; border: none; background: transparent;")
        header.addWidget(self._clock)
        header.addStretch(1)

        self._toggle = QPushButton("Hide")
        self._toggle.setStyleSheet(f"QPushButton {{ color: {TEXT_MUTED}; background: transparent; border: none; font-size: 11px; }} QPushButton:hover {{ color: {TEXT}; }}")
        self._toggle.setFlat(True)
        self._toggle.setCursor(Qt.PointingHandCursor)
        self._toggle.clicked.connect(self._toggle_body)
        header.addWidget(self._toggle)

        root.addLayout(header)

        self._body = QPlainTextEdit()
        self._body.setStyleSheet(f"QPlainTextEdit {{ background: transparent; color: {TEXT_MUTED}; border: none; font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 12px; }}")
        self._body.setReadOnly(True)
        self._body.setFrameShape(QFrame.NoFrame)
        # Raw native traces are private; only an explicit provider summary is rendered.
        self._body.setPlaceholderText(
            "Reasoning is active. A brief summary appears only if the model provides one."
        )
        self._body.setMaximumHeight(200)
        self._body.setMinimumHeight(60)
        root.addWidget(self._body)

        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(180)
        self._pulse_timer.timeout.connect(self._pulse)
        self._pulse_timer.start()

    def _pulse(self):
        if self._finished:
            self._pulse_timer.stop()
            return
        self._pulse_phase = (self._pulse_phase + 1) % 4
        self._indicator.set_phase(self._pulse_phase)

    def _tick(self):
        if self._finished:
            return
        seconds = int((datetime.now() - self._started).total_seconds())
        self._clock.setText(f"{seconds}s")

    def _toggle_body(self):
        self._expanded = not self._expanded
        self._body.setVisible(self._expanded)
        self._toggle.setText("Hide" if self._expanded else "Show")

    def set_phase(self, phase):
        """Keep the panel title aligned with the active generation phase."""
        if self._finished:
            return
        self._title.setText("Thinking" if str(phase).casefold() == "thinking" else "Reasoning summary")

    def append_delta(self, delta):
        if not delta:
            return
        bar = self._body.verticalScrollBar()
        # Only follow the stream when the reader is already at the bottom.
        # Moving the editor's own cursor to the end forces the viewport to
        # follow it, which yanks the view away from someone who scrolled up to
        # re-read earlier reasoning. When that happens, insert through a
        # standalone document cursor that never touches the editor cursor.
        at_bottom = bar.maximum() - bar.value() <= max(bar.singleStep(), 1)
        if at_bottom:
            cursor = self._body.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            self._body.setTextCursor(cursor)
            self._body.insertPlainText(delta)
            bar.setValue(bar.maximum())
        else:
            cursor = QTextCursor(self._body.document())
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(delta)
        self._has_content = True

    def finish(self):
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        self._pulse_timer.stop()
        self._tick()
        self._title.setText("Thinking summary" if self._has_content else "Thinking")
        self._indicator.set_finished(True)
        if self._has_content:
            # Keep the reasoning on screen after the stream ends. Auto-collapsing
            # here hid the summary the instant thinking finished — before the
            # answer appeared — which read as the panel "not showing". The body
            # is height-capped, so a finished summary stays compact until the
            # user explicitly hides it.
            self._expanded = True
            self._body.setVisible(True)
            self._toggle.setText("Hide")
        # A provider may expose native private thinking without a separate
        # displayable summary. Keep the panel visible and explain that honestly;
        # never substitute raw internal traces or fabricated reasoning.
        else:
            self._body.setPlaceholderText(
                "The model did not provide a separate, displayable reasoning summary."
            )

    @property
    def has_content(self):
        return bool(self._has_content)

    def is_finished(self):
        return bool(self._finished)


class TypingIndicator(QFrame):
    """Animated three-dot indicator shown while Nova is thinking."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("typingIndicator")
        self.setStyleSheet("QFrame#typingIndicator { background: transparent; border: none; }")
        self._phase = 0
        row = QHBoxLayout(self)
        row.setContentsMargins(38, 4, 0, 10)
        row.setSpacing(5)
        self._dots = []
        for _ in range(3):
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {TEXT_MUTED}; border: none; background: transparent;")
            row.addWidget(dot)
            self._dots.append(dot)
        row.addStretch()
        self._timer = QTimer(self)
        self._timer.setInterval(180)
        self._timer.timeout.connect(self._advance)
        self._timer.start()
        self._advance()

    def _advance(self):
        previous = self._phase
        self._phase = (self._phase + 1) % len(self._dots)
        for index in {previous, self._phase}:
            dot = self._dots[index]
            color = ACCENT if index == self._phase else TEXT_MUTED
            dot.setStyleSheet(f"color: {color}; border: none; background: transparent;")

    def stop(self):
        self._timer.stop()


class WelcomeWidget(QFrame):
    suggestion_selected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("welcomePanel")
        self.setStyleSheet("QFrame#welcomePanel { background: transparent; border: none; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 48, 0, 36)
        layout.setSpacing(12)
        layout.addStretch(1)

        mark = QLabel()
        mark.setFixedSize(54, 54)
        mark.setAlignment(Qt.AlignCenter)
        logo = load_nova_logo(44)
        if not logo.isNull():
            mark.setPixmap(logo)
        else:
            mark.setText("N")
        mark.setStyleSheet(
            f"background: {ACCENT_SOFT}; color: {ACCENT}; border: 1px solid {ACCENT_BORDER}; "
            "border-radius: 16px; font-size: 24px; font-weight: 800;"
        )
        layout.addWidget(mark, 0, Qt.AlignHCenter)

        title = QLabel("What should we build?")
        title.setAlignment(Qt.AlignHCenter)
        title.setStyleSheet(f"color: {TEXT}; font-size: 25px; font-weight: 750; border: none; background: transparent;")
        layout.addWidget(title)

        subtitle = QLabel("Ask, build, or analyze with your local agent.")
        subtitle.setAlignment(Qt.AlignHCenter)
        subtitle.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px; border: none; background: transparent;")
        layout.addWidget(subtitle)

        suggestions = QHBoxLayout()
        suggestions.setContentsMargins(0, 20, 0, 0)
        suggestions.setSpacing(10)
        for text in ("Explain a concept", "Write some code", "Analyze my files"):
            button = QPushButton(text)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                f"QPushButton {{ color: {TEXT}; background: {BG_RAISED}; border: 1px solid {BORDER}; "
                "border-radius: 10px; padding: 10px 14px; font-size: 12px; font-weight: 600; }"
                f"QPushButton:hover {{ background: {BG_HOVER}; border-color: {ACCENT_BORDER}; color: {ACCENT_HOVER}; }}"
            )
            button.clicked.connect(lambda checked=False, value=text: self.suggestion_selected.emit(value))
            suggestions.addWidget(button)
        suggestions.addStretch(1)
        layout.addLayout(suggestions)
        layout.addStretch(1)


class MessageWidget(QFrame):
    def __init__(self, role, text, attachments=None, font_size=16, parent=None,
                 incremental=False, on_block=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(0)
        is_user = role == "user"
        self.setObjectName("userMessageRow" if is_user else "assistantMessageRow")
        self.setStyleSheet(f"""
            QFrame#userMessageRow, QFrame#assistantMessageRow {{ background: transparent; border: none; }}
            QFrame#userBubble {{ background: {ACCENT_SOFT}; border: 1px solid {ACCENT_BORDER}; border-radius: 14px; }}
        """)
        row = QHBoxLayout(self)
        # Assistant replies need a clear vertical break after the activity panel.
        row.setContentsMargins(0, 16 if not is_user else 0, 0, 16)
        row.setSpacing(10)
        avatar = QLabel()
        avatar.setFixedSize(28, 28)
        avatar.setPixmap(make_avatar("Y" if is_user else "N", 28))
        avatar.setAlignment(Qt.AlignTop)
        avatar.setStyleSheet("border: none; background: transparent;")
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(6)
        name = QLabel("You" if is_user else "Nova")
        name.setStyleSheet(f"color: {TEXT}; font-size: 14px; font-weight: 650; border: none; background: transparent;")
        content.addWidget(name)
        add_markdown_content(
            content,
            text if text else ("Attached files" if attachments else " "),
            font_size=font_size if not is_user else 14,
            incremental=incremental and not is_user,
            on_block=on_block,
        )
        if is_user and attachments:
            badges = QHBoxLayout()
            badges.setContentsMargins(0, 4, 0, 0)
            badges.setSpacing(8)
            for path in attachments:
                filename = os.path.basename(path)
                try:
                    size_label = format_bytes(os.path.getsize(path))
                except OSError:
                    size_label = "Unavailable"
                badge = QLabel(f"{filename}  ·  {size_label}")
                badge.setStyleSheet(f"color: {TEXT}; background: {BG_INPUT}; border: 1px solid {BORDER}; border-radius: 7px; padding: 5px 9px; font-size: 11px;")
                badge.setToolTip(path)
                badges.addWidget(badge)
            badges.addStretch(1)
            content.addLayout(badges)
        if is_user:
            bubble = QFrame()
            bubble.setObjectName("userBubble")
            bubble.setMaximumWidth(760)
            bubble_layout = QVBoxLayout(bubble)
            bubble_layout.setContentsMargins(15, 11, 15, 11)
            bubble_layout.setSpacing(0)
            bubble_layout.addLayout(content)
            row.addStretch(1)
            row.addWidget(bubble, 0, Qt.AlignRight | Qt.AlignTop)
            row.addWidget(avatar, 0, Qt.AlignTop)
        else:
            row.addWidget(avatar, 0, Qt.AlignTop)
            row.addLayout(content, 1)


class EffortSlider(QSlider):
    """Six-stop slider with a softly animated halo around the active level."""

    LEVEL_COLORS = (TEXT_MUTED, "#7f8a9b", "#9aa5b5", ACCENT, ACCENT_HOVER, "#d0c4e5")

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._phase = 0.0
        self._visual_value = 0.0
        self._level_animation = QPropertyAnimation(self, b"visualValue", self)
        self._level_animation.setDuration(190)
        self._level_animation.setEasingCurve(QEasingCurve.InOutCubic)
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(40)
        self._pulse_timer.timeout.connect(self._advance_pulse)
        self.setTracking(True)
        self.valueChanged.connect(self._animate_level)

    @Property(float)
    def visualValue(self):
        return self._visual_value

    @visualValue.setter
    def visualValue(self, value):
        self._visual_value = float(value)
        self.update()

    def _animate_level(self, value):
        if self.isSliderDown():
            self._level_animation.stop()
            self.visualValue = float(value)
            return
        self._level_animation.stop()
        self._level_animation.setStartValue(self._visual_value)
        self._level_animation.setEndValue(float(value))
        self._level_animation.start()

    def showEvent(self, event):
        super().showEvent(event)
        self._pulse_timer.start()

    def hideEvent(self, event):
        self._pulse_timer.stop()
        super().hideEvent(event)

    def _advance_pulse(self):
        self._phase = (self._phase + 0.055) % (2 * math.pi)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.maximum() <= self.minimum():
            return
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        groove = self.style().subControlRect(
            QStyle.CC_Slider, option, QStyle.SC_SliderGroove, self
        )
        handle = self.style().subControlRect(
            QStyle.CC_Slider, option, QStyle.SC_SliderHandle, self
        )
        left = groove.left() + handle.width() / 2
        right = groove.right() - handle.width() / 2
        y = groove.center().y()
        span = max(1, self.maximum() - self.minimum())
        visual_index = max(float(self.minimum()), min(float(self.maximum()), self._visual_value))
        active_index = int(round(visual_index))
        active_x = left + (right - left) * (visual_index - self.minimum()) / span
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        for index in range(self.minimum(), self.maximum() + 1):
            x = left + (right - left) * (index - self.minimum()) / span
            color = QColor(self.LEVEL_COLORS[min(index, len(self.LEVEL_COLORS) - 1)])
            if index == active_index:
                x = active_x
                pulse = (math.sin(self._phase) + 1.0) / 2.0
                halo = QColor(color)
                halo.setAlpha(int(35 + pulse * 35))
                painter.setPen(Qt.NoPen)
                painter.setBrush(halo)
                painter.drawEllipse(QPointF(x, y), 7.0 + pulse * 1.3, 7.0 + pulse * 1.3)
                painter.setBrush(color)
                painter.drawEllipse(QPointF(x, y), 3.4, 3.4)
            else:
                color.setAlpha(145)
                painter.setPen(Qt.NoPen)
                painter.setBrush(color)
                painter.drawEllipse(QPointF(x, y), 2.0, 2.0)
        painter.end()



class EffortSelector(QWidget):
    changed = Signal(str)

    def __init__(self, parent=None, levels=None):
        super().__init__(parent)
        self._levels = []
        self.setStyleSheet("QWidget { background: transparent; border: none; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self._slider = EffortSlider()
        self._slider.setRange(0, 0)
        self._slider.setSingleStep(1)
        self._slider.setPageStep(1)
        self._slider.setTickPosition(QSlider.TicksBelow)
        self._slider.setTickInterval(1)
        self._slider.setFixedWidth(360)
        self._slider.setFixedHeight(46)
        self._slider.setStyleSheet(f"""
            QSlider {{ border: none; background: transparent; padding: 0 20px; }}
            QSlider::groove:horizontal {{ height: 3px; background: {BORDER}; border-radius: 2px; }}
            QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
            QSlider::handle:horizontal {{ background: {TEXT}; border: 2px solid {ACCENT_BORDER}; width: 13px; height: 13px; margin: -6px 0; border-radius: 7px; }}
            QSlider::handle:horizontal:hover {{ border-color: {ACCENT_HOVER}; }}
            QSlider::add-page:horizontal {{ background: {BORDER}; }}
        """)
        self._slider.valueChanged.connect(self._changed)
        layout.addWidget(self._slider)

        self._labels_host = QWidget()
        self._labels = QHBoxLayout(self._labels_host)
        self._labels.setContentsMargins(27, 0, 27, 0)
        self._labels.setSpacing(0)
        layout.addWidget(self._labels_host)
        self.set_levels(levels or [])

    def set_levels(self, levels, selected=None):
        from model.capabilities import effort_label
        allowed = []
        for value in levels or ():
            value = str(value).strip().casefold()
            if value and value not in allowed:
                allowed.append(value)
        self._levels = allowed

        self._slider.blockSignals(True)
        self._slider.setRange(0, max(0, len(allowed) - 1))
        self._slider.setEnabled(len(allowed) > 1)
        self._slider.setVisible(len(allowed) > 1)
        self._slider.setValue(allowed.index(selected) if selected in allowed else 0)
        self._slider.visualValue = float(self._slider.value())
        self._slider.blockSignals(False)

        while self._labels.count():
            item = self._labels.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for value in allowed:
            label = QLabel(effort_label(value))
            label.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
            label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            label.setStyleSheet(
                f"color: {TEXT_MUTED}; font-size: 10px; background: transparent; border: none;"
            )
            self._labels.addWidget(label, 1)
        self._labels_host.setVisible(bool(allowed))
        self.setVisible(bool(allowed))
        self._set_aura(self._slider.value())

    def _set_aura(self, index):
        self._slider.setProperty("activeLevel", index)
        self._slider.update()

    def _changed(self, index):
        if 0 <= index < len(self._levels):
            self._set_aura(index)
            self.changed.emit(self._levels[index])

    def value(self):
        return self._levels[self._slider.value()] if self._levels else None

    def set_value(self, name):
        if name not in self._levels:
            return
        index = self._levels.index(name)
        self._slider.blockSignals(True)
        self._slider.setValue(index)
        self._slider.visualValue = float(index)
        self._slider.blockSignals(False)
        self._set_aura(index)



class RemoteModelDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Add remote model')
        self.setModal(True)
        self.resize(480, 470)
        self.setStyleSheet(f'QDialog {{ background: {BG_MAIN}; color: {TEXT}; }} QLabel {{ color: {TEXT}; }} QLineEdit {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 8px; padding: 9px; }} QPushButton {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 12px; }}')
        layout = QVBoxLayout(self)
        self.name = QLineEdit(); self.name.setPlaceholderText('Display name, e.g. Claude Sonnet')
        self.openai = QRadioButton('OpenAI-compatible API')
        self.anthropic = QRadioButton('Anthropic Claude API')
        self.openai.setChecked(True)
        self.base = QLineEdit('https://api.openai.com/v1')
        self.model = QLineEdit(); self.model.setPlaceholderText('Model name / model ID')
        self.key = QLineEdit(); self.key.setEchoMode(QLineEdit.Password); self.key.setPlaceholderText('API key')
        self.reveal = QToolButton(); self.reveal.setText('Show'); self.reveal.setCheckable(True)
        self.reveal.toggled.connect(lambda value: (self.key.setEchoMode(QLineEdit.Normal if value else QLineEdit.Password), self.reveal.setText('Hide' if value else 'Show')))
        key_row = QHBoxLayout(); key_row.addWidget(self.key, 1); key_row.addWidget(self.reveal)
        for label, widget in [('Model provider', self.openai), ('', self.anthropic), ('Profile name', self.name), ('Base URL', self.base), ('Model name', self.model)]:
            if label: layout.addWidget(QLabel(label))
            layout.addWidget(widget)
        layout.addWidget(QLabel('API key')); layout.addLayout(key_row)
        self.anthropic.toggled.connect(self._provider_changed)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save); buttons.rejected.connect(self.reject)
        layout.addStretch(1); layout.addWidget(buttons)
    def _provider_changed(self, checked):
        if checked:
            self.base.setText('https://api.anthropic.com')
            self.model.setPlaceholderText('e.g. claude-sonnet-4-20250514')
        else:
            self.base.setText('https://api.openai.com/v1')
            self.model.setPlaceholderText('e.g. gpt-4o-mini')
    def _save(self):
        if not self.name.text().strip() or not self.model.text().strip() or not self.key.text().strip():
            QMessageBox.warning(self, 'Missing information', 'Name, model, and API key are required.')
            return
        self.accept()
    def values(self):
        return {'name': self.name.text().strip(), 'provider': 'anthropic' if self.anthropic.isChecked() else 'openai', 'base_url': self.base.text().strip(), 'model': self.model.text().strip(), 'api_key': self.key.text().strip()}

class ModelSettingsDialog(QDialog):
    saved = Signal(dict)
    cancelled = Signal()

    def __init__(self, settings, installed_models, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model settings")
        self.setModal(False)
        self.setWindowFlags(Qt.Widget)
        self.setObjectName("settingsDialog")
        available = self.screen().availableGeometry() if self.screen() else QApplication.primaryScreen().availableGeometry()
        dialog_width = min(820, max(560, available.width() - 64))
        dialog_height = min(900, max(420, available.height() - 64))
        self.setMinimumSize(min(560, dialog_width), min(420, dialog_height))
        self.setMaximumSize(dialog_width, dialog_height)
        self.resize(dialog_width, dialog_height)
        self.setStyleSheet(f"""
            QDialog#settingsDialog {{ background: {BG_MAIN}; color: {TEXT}; }}
            QLabel {{ color: {TEXT}; }}
            QLineEdit {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 9px; padding: 10px 12px; min-height: 22px; selection-background-color: {ACCENT_SOFT}; }}
            QLineEdit:focus {{ border: 1px solid {ACCENT}; }}
            QRadioButton {{ color: {TEXT}; spacing: 9px; padding: 7px 2px; }}
            QRadioButton::indicator {{ width: 16px; height: 16px; }}
            QPushButton {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 9px; padding: 9px 16px; min-width: 86px; }}
            QPushButton:hover {{ background: {BG_HOVER}; border-color: {ACCENT_BORDER}; }}
        """)

        self._settings = dict(settings)
        self._installed = list(installed_models or [])
        self._existing_key = str(settings.get("api_key", "") or "")
        try:
            self._remote_profiles = json.loads(settings.get("remote_models", "[]") or "[]")
            if not isinstance(self._remote_profiles, list):
                self._remote_profiles = []
        except (TypeError, json.JSONDecodeError):
            self._remote_profiles = []
        self._active_remote_id = str(settings.get("active_remote_model_id", "") or "")
        self._avatar_path = str(settings.get("profile_avatar", "") or "")

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        scroll = QScrollArea(self)
        scroll.setObjectName("settingsScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setStyleSheet(f"QScrollArea#settingsScrollArea {{ background: transparent; border: none; }} QScrollBar:vertical {{ background: {BG_MAIN}; width: 9px; margin: 4px 2px; }} QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 28px; }} QScrollBar::handle:vertical:hover {{ background: {BG_HOVER}; }} QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}")
        content = QWidget()
        content.setObjectName("settingsContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(28, 25, 28, 24)
        layout.setSpacing(15)
        scroll.setWidget(content)
        root_layout.addWidget(scroll)

        navigation = QHBoxLayout()
        back_button = QPushButton("Back to workspace")
        back_button.setCursor(Qt.PointingHandCursor)
        back_button.setStyleSheet(
            f"QPushButton {{ color: {TEXT_MUTED}; background: transparent; border: none; "
            f"padding: 0 0 8px 0; text-align: left; }} QPushButton:hover {{ color: {ACCENT_HOVER}; }}"
        )
        back_button.clicked.connect(self.cancelled.emit)
        navigation.addWidget(back_button)
        navigation.addStretch(1)
        layout.addLayout(navigation)

        brand = QLabel("NOVA  /  SETTINGS")
        brand.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 800; letter-spacing: 2px;")
        layout.addWidget(brand)
        heading = QLabel("Model & connections")
        heading.setStyleSheet("font-size: 23px; font-weight: 750; border: none; background: transparent;")
        layout.addWidget(heading)

        note = QLabel("Local keeps everything on this computer. Remote sends your messages, file contents, tool results, and any profile or custom instructions you enable to the provider you configure.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; border: none; background: transparent;")
        layout.addWidget(note)

        provider_title = QLabel("PROVIDER")
        provider_title.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; padding-top: 10px;")
        layout.addWidget(provider_title)
        provider_rule = QFrame()
        provider_rule.setFixedHeight(1)
        provider_rule.setStyleSheet(f"background: {BORDER}; border: none;")
        layout.addWidget(provider_rule)

        self.local_radio = QRadioButton("Local model  ·  Ollama")
        layout.addWidget(self.local_radio)

        self.local_model = QLineEdit(str(settings.get("local_model", "") or ""))
        self.local_model.setPlaceholderText("Model name, e.g. qwen2.5:3b (blank = auto-detect)")
        layout.addWidget(self.local_model)

        if self._installed:
            hint = QLabel("Installed: " + ", ".join(self._installed[:6]))
            hint.setWordWrap(True)
            hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; border: none; background: transparent;")
            layout.addWidget(hint)

        recommended = QLabel(
            "RECOMMENDED AGENT MODELS  ·  Ollama\n"
            "Qwen2.5-Coder 14B  ·  qwen2.5-coder:14b\n"
            "GPT-OSS 20B  ·  gpt-oss:20b\n"
            "Gemma 4  ·  gemma4\n"
            "Qwen3.5 35B-A3B  ·  qwen3.5:35b-a3b (high-memory model)\n"
            "Remote: Claude and other configured API models are supported."
        )
        recommended.setWordWrap(True)
        recommended.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; border: none; "
            "background: transparent; padding: 5px 0;"
        )
        layout.addWidget(recommended)

        self.remote_radio = QRadioButton("Remote API  ·  OpenAI-compatible")
        layout.addWidget(self.remote_radio)

        self.api_base = QLineEdit(str(settings.get("api_base_url", "") or ""))
        self.api_base.setPlaceholderText("https://api.openai.com/v1")
        layout.addWidget(self._labelled("Base URL", self.api_base))

        self.api_model = QLineEdit(str(settings.get("api_model", "") or ""))
        self.api_model.setPlaceholderText("e.g. gpt-4o-mini, or a gateway model id")
        layout.addWidget(self._labelled("Model", self.api_model))

        key_row = QHBoxLayout()
        self.api_key = QLineEdit(self._existing_key)
        self.api_key.setEchoMode(QLineEdit.Password)
        self.api_key.setPlaceholderText("API key")
        self.key_visibility = QToolButton()
        self.key_visibility.setText("Show")
        self.key_visibility.setCheckable(True)
        self.key_visibility.toggled.connect(lambda visible: (self.api_key.setEchoMode(QLineEdit.Normal if visible else QLineEdit.Password), self.key_visibility.setText("Hide" if visible else "Show")))
        key_row.addWidget(self.api_key, 1)
        key_row.addWidget(self.key_visibility)
        key_wrap = QWidget()
        key_wrap.setLayout(key_row)
        layout.addWidget(self._labelled("API key", key_wrap))

        remote_title = QLabel("SAVED REMOTE MODELS")
        remote_title.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; padding-top: 12px;")
        layout.addWidget(remote_title)
        self.remote_list = QListWidget()
        self.remote_list.setMaximumHeight(100)
        self.remote_list.setStyleSheet(f"QListWidget {{ background: {BG_PANEL}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px; }} QListWidget::item {{ padding: 7px; border-radius: 5px; }} QListWidget::item:selected {{ background: {BG_SELECTED}; border: 1px solid {ACCENT_BORDER}; }}")
        for profile in self._remote_profiles:
            if isinstance(profile, dict):
                self.remote_list.addItem(str(profile.get("name", "Remote model")) + "  ·  " + str(profile.get("model", "")))
                if str(profile.get("id", "")) == self._active_remote_id:
                    self.remote_list.setCurrentRow(self.remote_list.count() - 1)
        layout.addWidget(self.remote_list)
        self.remote_list.itemClicked.connect(lambda _item: self.remote_radio.setChecked(True))
        remote_actions = QHBoxLayout()
        add_remote = QPushButton("+ Add New Model")
        remove_remote = QPushButton("Remove Selected")
        add_remote.clicked.connect(self._add_remote_model)
        remove_remote.clicked.connect(self._remove_remote_model)
        remote_actions.addWidget(add_remote)
        remote_actions.addWidget(remove_remote)
        layout.addLayout(remote_actions)

        context_title = QLabel("CONTEXT WINDOW")
        context_title.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; padding-top: 12px;")
        layout.addWidget(context_title)
        self.context_window_spin = QSpinBox()
        self.context_window_spin.setRange(4096, 131072)
        self.context_window_spin.setSingleStep(1024)
        self.context_window_spin.setSuffix(" tokens")
        try:
            self.context_window_spin.setValue(max(4096, min(131072, int(settings.get("context_window_tokens", "16384")))))
        except (TypeError, ValueError):
            self.context_window_spin.setValue(16384)
        self.context_window_spin.setStyleSheet(f"QSpinBox {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 9px; padding: 8px 10px; min-height: 22px; }} QSpinBox:focus {{ border: 1px solid {ACCENT}; }}")
        context_note = QLabel("Maximum prompt context for this chat. A new chat is required after the current context budget is full. Local Ollama uses this value as num_ctx.")
        context_note.setWordWrap(True)
        context_note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; border: none; background: transparent;")
        layout.addWidget(self._labelled("Context window size", self.context_window_spin))
        layout.addWidget(context_note)

        instructions_title = QLabel("MODEL INSTRUCTIONS")
        instructions_title.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; padding-top: 12px;")
        layout.addWidget(instructions_title)
        self.model_instructions = QPlainTextEdit(str(settings.get("model_instructions", "") or ""))
        self.model_instructions.setPlaceholderText("Tell Nova how you want it to respond and collaborate...")
        self.model_instructions.setMaximumHeight(95)
        self.model_instructions.setStyleSheet(f"QPlainTextEdit {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 9px; padding: 9px; }}")
        layout.addWidget(self.model_instructions)
        profile_title = QLabel("YOUR INFO")
        profile_title.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; padding-top: 12px;")
        layout.addWidget(profile_title)
        self.profile_name = QLineEdit(str(settings.get("profile_name", "") or ""))
        self.profile_name.setPlaceholderText("Name (optional)")
        self.profile_age = QLineEdit(str(settings.get("profile_age", "") or ""))
        self.profile_age.setPlaceholderText("Age (optional)")
        self.profile_occupation = QLineEdit(str(settings.get("profile_occupation", "") or ""))
        self.profile_occupation.setPlaceholderText("Work / study / role (optional)")
        layout.addWidget(self._labelled("Name", self.profile_name))
        layout.addWidget(self._labelled("Age", self.profile_age))
        layout.addWidget(self._labelled("Occupation", self.profile_occupation))
        avatar_row = QHBoxLayout()
        self.avatar_label = QLabel(os.path.basename(self._avatar_path) if self._avatar_path else "Default user avatar")
        self.avatar_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        avatar_row.addWidget(self.avatar_label, 1)
        avatar_button = QPushButton("Choose profile picture")
        avatar_button.clicked.connect(self._choose_profile_avatar)
        avatar_row.addWidget(avatar_button)
        layout.addLayout(avatar_row)

        font_title = QLabel("ASSISTANT TEXT SIZE")
        font_title.setStyleSheet(f"color: {ACCENT}; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; padding-top: 10px;")
        layout.addWidget(font_title)
        font_rule = QFrame()
        font_rule.setFixedHeight(1)
        font_rule.setStyleSheet(f"background: {BORDER}; border: none;")
        layout.addWidget(font_rule)
        font_row = QHBoxLayout()
        font_hint = QLabel("Nova response font")
        font_hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        font_row.addWidget(font_hint)
        font_row.addStretch(1)
        self.font_value = QLabel(f'{settings.get("assistant_font_size", "19")} px')
        self.font_value.setStyleSheet(f"color: {ACCENT}; font-weight: 700;")
        font_row.addWidget(self.font_value)
        layout.addLayout(font_row)
        self.font_slider = QSlider(Qt.Horizontal)
        self.font_slider.setRange(15, 24)
        try:
            self.font_slider.setValue(max(15, min(24, int(settings.get("assistant_font_size", "19")))))
        except (TypeError, ValueError):
            self.font_slider.setValue(19)
        self.font_slider.setTickPosition(QSlider.TicksBelow)
        self.font_slider.setTickInterval(1)
        self.font_slider.valueChanged.connect(lambda value: self.font_value.setText(f"{value} px"))
        self.font_slider.setStyleSheet(f"QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }} QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }} QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -6px 0; border-radius: 7px; }}")
        layout.addWidget(self.font_slider)

        # Turn the long settings form into clear product categories.
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.setObjectName("settingsTabs")
        tabs.setStyleSheet(f"""
            QTabWidget#settingsTabs::pane {{ border: 1px solid {BORDER}; border-radius: 10px; background: {BG_PANEL}; top: -1px; }}
            QTabBar::tab {{ color: {TEXT_MUTED}; background: transparent; border: 1px solid transparent; padding: 10px 15px; margin-right: 4px; font-size: 12px; }}
            QTabBar::tab:selected {{ color: {TEXT}; background: {BG_PANEL}; border-color: {BORDER}; border-bottom-color: {BG_PANEL}; border-top-left-radius: 7px; border-top-right-radius: 7px; }}
            QTabBar::tab:hover:!selected {{ color: {TEXT}; background: {BG_INPUT}; border-radius: 7px; }}
        """)
        tab_pages = {}
        tab_layouts = {}
        for key, label in (("models", "Models"), ("context", "Context"), ("instructions", "Instructions"), ("profile", "Profile"), ("appearance", "Appearance")):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(16, 14, 16, 16)
            page_layout.setSpacing(12)
            tab_pages[key] = page
            tab_layouts[key] = page_layout
            tabs.addTab(page, label)

        active_page = "models"
        markers = {
            "CONTEXT WINDOW": "context",
            "MODEL INSTRUCTIONS": "instructions",
            "YOUR INFO": "profile",
            "ASSISTANT TEXT SIZE": "appearance",
        }
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None and isinstance(widget, QLabel):
                marker = widget.text().strip()
                if marker in markers:
                    active_page = markers[marker]
            if widget is not None:
                tab_layouts[active_page].addWidget(widget)
            elif item.layout() is not None:
                nested_layout = item.layout()
                nested_layout.setParent(None)
                tab_layouts[active_page].addLayout(nested_layout)
            else:
                tab_layouts[active_page].addItem(item)
        for page_layout in tab_layouts.values():
            page_layout.addStretch(1)
        layout.addWidget(tabs)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; border: none; background: transparent; padding: 5px 2px;")
        layout.addWidget(self.status)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.cancelled.emit)
        buttons.setStyleSheet(f"QDialogButtonBox {{ border: none; }} QPushButton {{ min-width: 104px; min-height: 38px; }}")
        layout.addStretch(1)
        layout.addWidget(buttons)

        if str(settings.get("provider", "local")).lower() == "remote":
            self.remote_radio.setChecked(True)
        else:
            self.local_radio.setChecked(True)

        for widget in (self.local_radio, self.remote_radio):
            widget.toggled.connect(self._refresh)
        for widget in (self.api_base, self.api_model, self.api_key):
            widget.textChanged.connect(self._refresh)
        self._refresh()

    @staticmethod
    def _labelled(text, widget):
        box = QWidget()
        inner = QVBoxLayout(box)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(4)
        label = QLabel(text)
        label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; border: none; background: transparent;")
        inner.addWidget(label)
        inner.addWidget(widget)
        return box

    def _refresh(self):
        remote = self.remote_radio.isChecked()
        for widget in (self.api_base, self.api_model, self.api_key):
            widget.setEnabled(remote)
        self.local_model.setEnabled(not remote)
        self.status.setText(summarise_backend(self.values()))

    def values(self):
        typed_key = self.api_key.text().strip()
        selected = self.remote_list.currentRow()
        active_id = self._active_remote_id
        if 0 <= selected < len(self._remote_profiles):
            active_id = str(self._remote_profiles[selected].get("id", ""))
        active_profile = self._remote_profiles[selected] if 0 <= selected < len(self._remote_profiles) else {}
        return {
            "provider": "remote" if self.remote_radio.isChecked() else "local",
            "local_model": self.local_model.text().strip(),
            "api_base_url": str(active_profile.get("base_url") or self.api_base.text().strip()),
            "api_model": str(active_profile.get("model") or self.api_model.text().strip()),
            "api_key": str(active_profile.get("api_key") or typed_key or self._existing_key),
            "assistant_font_size": str(self.font_slider.value()),
            "context_window_tokens": str(self.context_window_spin.value()),
            "remote_models": json.dumps(self._remote_profiles, ensure_ascii=False),
            "active_remote_model_id": active_id,
            "model_instructions": self.model_instructions.toPlainText().strip(),
            "profile_name": self.profile_name.text().strip(),
            "profile_age": self.profile_age.text().strip(),
            "profile_occupation": self.profile_occupation.text().strip(),
            "profile_avatar": self._avatar_path,
        }

    def _choose_profile_avatar(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose profile picture', '', 'Images (*.png *.jpg *.jpeg *.webp *.bmp)')
        if path:
            self._avatar_path = os.path.abspath(path)
            self.avatar_label.setText(os.path.basename(path))

    def _add_remote_model(self):
        dialog = RemoteModelDialog(self)
        if dialog.exec() == QDialog.Accepted:
            profile = dialog.values()
            profile['id'] = uuid.uuid4().hex
            self._remote_profiles.append(profile)
            self.remote_list.addItem(profile['name'] + '  ·  ' + profile['model'])
            self.remote_list.setCurrentRow(self.remote_list.count() - 1)
            self.remote_radio.setChecked(True)
            self._refresh()

    def _remove_remote_model(self):
        row = self.remote_list.currentRow()
        if 0 <= row < len(self._remote_profiles):
            self._remote_profiles.pop(row)
            self.remote_list.takeItem(row)
            if self.remote_list.count():
                self.remote_list.setCurrentRow(0)
            else:
                self._active_remote_id = ""
                self.remote_radio.setChecked(False)
                self.local_radio.setChecked(True)
    def _on_save(self):
        values = self.values()
        if values["provider"] == "remote":
            if not values["api_model"]:
                self.status.setText("A model name is required for remote mode.")
                return
            if not values["api_key"]:
                self.status.setText("An API key is required for remote mode.")
                return
        self.saved.emit(values)


class NovaWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self._settings = load_settings()
        self._backend_error = ""
        self._effort = str(self._settings.get("effort") or "medium")
        self._model_capabilities = {}
        self._model_capability_cache = {}
        self._model_capability_workers = set()
        self._model_capability_retry_counts = {}
        apply_to_environment(self._settings)

        self.core = self._create_core()
        self.core.set_access(**DEFAULT_ACCESS)
        self._apply_effort(self._effort)
        
        self.chat_store = ChatStore()
        saved_chats = self.chat_store.list_chats()
        self.current_chat_id = saved_chats[0]["id"] if saved_chats else None
        
        self.thread = None
        self.worker = None
        self._active_workers = set()
        self._entrance_animations = set()
        self._typing_indicator = None
        self._scroll_pending = False
        self.busy = False
        self._context_full = False
        self.thinking_panel = None
        self.task_plan_panel = None
        self.activity_panel = None
        self.thinking_enabled = False
        self.streaming_message = None
        self.attachments = []
        self._agent_sessions = [{
            "id": uuid.uuid4().hex,
            "title": "Agent 1",
            "core": self.core,
            "chat_id": self.current_chat_id,
            "attachments": [],
        }]
        self._active_agent_index = 0
        self._agent_tab_counter = 1
        self._changing_agent_tabs = False

        self.setWindowTitle("Nova")
        logo = load_nova_logo(256)
        if not logo.isNull():
            self.setWindowIcon(QIcon(logo))
        self.setMinimumSize(960, 640)
        self.resize(1240, 820)
        
        self._installed_models = []
        self._model_discovery_error = ""
        self._model_discovery_done = False
        self._stick_to_bottom = True
        self._model_discovery_worker = None
        self._build_ui()
        if self._sidebar_collapsed:
            self.sidebar.setMinimumWidth(0)
            self.sidebar.setVisible(False)
            self.sidebar.setMaximumWidth(0)
        self._apply_theme()
        self._refresh_chat_history()
        self._render_current_chat()
        self._remote_model_catalog = {}
        self._remote_model_discovery_worker = None
        self._start_model_discovery()
        self._probe_model_capabilities()

    def _show_shutdown_timeout(self, worker_name):
        """Explain why closing is deferred while a background worker is alive."""
        QMessageBox.information(
            self,
            "Nova is still stopping",
            (
                f"{worker_name} is taking longer than expected to stop. "
                "Nova has kept the window open to avoid destroying a running "
                "background thread. Wait for the operation to finish, then close Nova again."
            ),
        )

    def closeEvent(self, event):
        workers = list(getattr(self, "_active_workers", set()))
        for active_worker in workers:
            if active_worker.isRunning():
                active_worker.request_stop()
        for active_worker in workers:
            if active_worker.isRunning() and not active_worker.wait(1800):
                self._show_shutdown_timeout("The current model or tool operation")
                event.ignore()
                return
        discovery_workers = [
            ("Local model discovery", self._model_discovery_worker),
            ("Remote model discovery", self._remote_model_discovery_worker),
            *[("Model capability detection", worker) for worker in self._model_capability_workers],
        ]
        for worker_name, discovery_worker in discovery_workers:
            if discovery_worker is not None and discovery_worker.isRunning():
                if not discovery_worker.wait(4500):
                    self._show_shutdown_timeout(worker_name)
                    event.ignore()
                    return
        super().closeEvent(event)

    def _create_core(self):
        try:
            return NovaCore()
        except RuntimeError as exc:
            self._backend_error = str(exc)
            os.environ["NOVA_PROVIDER"] = "local"
            for name in ("NOVA_API_KEY", "NOVA_API_MODEL", "NOVA_API_BASE_URL"):
                os.environ.pop(name, None)
            self._settings["provider"] = "local"
            return NovaCore()

    def _rebuild_core(self):
        access = self.core.get_access() if getattr(self, "core", None) else dict(DEFAULT_ACCESS)
        try:
            new_core = NovaCore()
        except RuntimeError as exc:
            return False
        new_core.set_access(**{**DEFAULT_ACCESS, **access})
        self.core = new_core
        self._apply_effort(self._effort)
        self._sync_active_agent_session()
        return True

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        self.splitter = splitter
        splitter.setHandleWidth(1)
        root_layout.addWidget(splitter)

        self._sidebar_collapsed = str(
            self._settings.get("sidebar_collapsed", "false")
        ).strip().lower() == "true"
        self._sidebar_animation = None

        sidebar = QFrame()
        self.sidebar = sidebar
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(236)
        sidebar.setMaximumWidth(280)
        sidebar.setStyleSheet(f"QFrame#sidebar {{ background: {BG_PANEL}; border-right: 1px solid {BORDER}; }}")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(16, 20, 14, 16)
        sidebar_layout.setSpacing(12)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(0, 0, 0, 0)
        brand_row.setSpacing(11)
        brand_mark = QLabel()
        brand_mark.setAlignment(Qt.AlignCenter)
        brand_mark.setFixedSize(36, 36)
        brand_logo = load_nova_logo(32)
        if not brand_logo.isNull():
            brand_mark.setPixmap(brand_logo)
        else:
            brand_mark.setText("N")
        brand_mark.setStyleSheet(
            f"background: {ACCENT_SOFT}; color: {ACCENT}; border: 1px solid {ACCENT_BORDER}; "
            "border-radius: 11px; font-size: 18px; font-weight: 800;"
        )
        brand_row.addWidget(brand_mark)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(1)
        title = QLabel("Nova")
        title.setStyleSheet(f"font-size: 18px; font-weight: 750; color: {TEXT}; border: none; background: transparent;")
        subtitle = QLabel("AGENT WORKSPACE")
        subtitle.setStyleSheet(f"font-size: 9px; color: {TEXT_MUTED}; border: none; background: transparent;")
        brand_text.addWidget(title)
        brand_text.addWidget(subtitle)
        brand_row.addLayout(brand_text)
        brand_row.addStretch(1)
        sidebar_layout.addLayout(brand_row)

        new_chat_btn = QPushButton("  New chat")
        new_chat_btn.setIcon(make_icon("plus", ACCENT, 16, 2.2))
        new_chat_btn.setFixedHeight(42)
        new_chat_btn.setCursor(Qt.PointingHandCursor)
        new_chat_btn.setStyleSheet(
            f"QPushButton {{ background: {ACCENT_SOFT}; border: 1px solid {ACCENT_BORDER}; border-radius: 10px; "
            f"padding: 0 12px; color: {TEXT}; font-weight: 650; text-align: left; }}"
            f"QPushButton:hover {{ background: {BG_SELECTED}; border-color: {ACCENT}; }}"
            f"QPushButton:pressed {{ background: {BG_INPUT}; }}"
        )
        new_chat_btn.clicked.connect(self._new_chat)
        sidebar_layout.addWidget(new_chat_btn)

        self.chat_search = QLineEdit()
        self.chat_search.setPlaceholderText("Search chats")
        self.chat_search.setClearButtonEnabled(True)
        self.chat_search.setFixedHeight(34)
        self.chat_search.setStyleSheet(
            f"QLineEdit {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; "
            "border-radius: 9px; padding: 0 10px; selection-background-color: "
            f"{ACCENT_SOFT}; }} QLineEdit:focus {{ border-color: {ACCENT_BORDER}; }}"
        )
        self.chat_search.textChanged.connect(self._filter_chat_history)
        sidebar_layout.addWidget(self.chat_search)

        label_chats = QLabel("RECENT CHATS")
        label_chats.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 1px; margin-top: 4px; border: none; background: transparent;")
        sidebar_layout.addWidget(label_chats)

        self.chat_list = QListWidget()
        self.chat_list.setFrameShape(QFrame.NoFrame)
        self.chat_list.setSpacing(4)
        self.chat_list.setTextElideMode(Qt.ElideRight)
        self.chat_list.setUniformItemSizes(True)
        self.chat_list.setStyleSheet(
            f"QListWidget {{ background: transparent; border: none; outline: none; }}"
            f"QListWidget::item {{ color: {TEXT_MUTED}; padding: 0 11px; min-height: 42px; "
            f"border: 1px solid transparent; border-radius: 9px; }}"
            f"QListWidget::item:hover {{ background: {BG_HOVER}; color: {TEXT}; }}"
            f"QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; border: 1px solid {ACCENT_BORDER}; }}"
        )
        self.chat_list.itemClicked.connect(self._on_chat_selected)
        sidebar_layout.addWidget(self.chat_list, 1)

        settings_btn = QPushButton("  Settings")
        settings_btn.setIcon(make_icon("settings", TEXT_MUTED, 16))
        settings_btn.setFixedHeight(40)
        settings_btn.setCursor(Qt.PointingHandCursor)
        settings_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: 1px solid transparent; border-radius: 9px; "
            f"text-align: left; padding: 0 10px; color: {TEXT_MUTED}; font-size: 13px; }}"
            f"QPushButton:hover {{ color: {TEXT}; background: {BG_INPUT}; border-color: {BORDER}; }}"
        )
        settings_btn.clicked.connect(self._open_model_settings)
        sidebar_layout.addWidget(settings_btn)
        splitter.addWidget(sidebar)

        main_content = QStackedWidget()
        main_content.setObjectName("workspaceViews")
        main_content.setStyleSheet(f"QStackedWidget#workspaceViews {{ background: {BG_MAIN}; border: none; }}")

        workspace_page = QWidget()
        self.workspace_page = workspace_page
        workspace_layout = QVBoxLayout(workspace_page)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)

        self._status_phase = 0
        self._activity_text = ""
        self._answer_started = False
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(420)
        self._status_timer.timeout.connect(self._animate_status)

        header = QFrame()
        header.setObjectName("workspaceHeader")
        header.setFixedHeight(64)
        header.setStyleSheet(f"QFrame#workspaceHeader {{ background: {BG_MAIN}; border-bottom: 1px solid {BORDER}; }}")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 10, 16, 10)
        header_layout.setSpacing(10)

        self.sidebar_toggle = QPushButton("☰")
        self.sidebar_toggle.setFixedSize(34, 34)
        self.sidebar_toggle.setToolTip("Hide or show the sidebar")
        self.sidebar_toggle.setCursor(Qt.PointingHandCursor)
        self.sidebar_toggle.setStyleSheet(
            f"QPushButton {{ color: {TEXT_MUTED}; background: transparent; border: 1px solid transparent; "
            f"border-radius: 9px; font-size: 16px; }} QPushButton:hover {{ color: {TEXT}; background: {BG_INPUT}; border-color: {BORDER}; }}"
        )
        self.sidebar_toggle.clicked.connect(self._toggle_sidebar)
        header_layout.addWidget(self.sidebar_toggle)

        self.agent_tabs = QTabWidget()
        self.agent_tabs.setObjectName("agentTabs")
        self.agent_tabs.setDocumentMode(True)
        self.agent_tabs.setTabsClosable(False)
        self.agent_tabs.setMovable(True)
        self.agent_tabs.setFixedHeight(40)
        self.agent_tabs.setStyleSheet(f"""
            QTabWidget#agentTabs::pane {{ border: none; background: transparent; }}
            QTabBar::tab {{ color: {TEXT_MUTED}; background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 7px 32px 7px 12px; min-width: 88px; max-width: 190px; margin-right: 4px; }}
            QTabBar::tab:selected {{ color: {TEXT}; background: {BG_RAISED}; border-color: {BORDER}; }}
            QTabBar::tab:hover:!selected {{ color: {TEXT}; background: {BG_HOVER}; }}
        """)
        self.agent_tab_bar = self.agent_tabs.tabBar()
        self.agent_tab_bar.setExpanding(False)
        self.agent_tab_bar.setDrawBase(False)
        self.agent_tab_bar.setElideMode(Qt.ElideRight)
        self.agent_tabs.addTab(QWidget(), "Agent 1")
        self._install_agent_tab_close_button(0)
        self.agent_tabs.currentChanged.connect(self._on_agent_tab_changed)
        self.agent_tab_bar.tabMoved.connect(self._on_agent_tab_moved)
        header_layout.addWidget(self.agent_tabs, 1)

        add_agent_tab = QPushButton("+")
        add_agent_tab.setFixedSize(30, 30)
        add_agent_tab.setToolTip("New agent tab")
        add_agent_tab.setCursor(Qt.PointingHandCursor)
        add_agent_tab.setStyleSheet(
            f"QPushButton {{ color: {TEXT_MUTED}; background: transparent; border: 1px solid {BORDER}; "
            f"border-radius: 9px; font-size: 18px; }} QPushButton:hover {{ color: {TEXT}; background: {BG_INPUT}; }}"
        )
        add_agent_tab.clicked.connect(self._new_agent_tab)
        header_layout.addWidget(add_agent_tab)
        header_layout.addSpacing(8)

        self.status_row = QWidget()
        self.status_row.setAttribute(Qt.WA_TranslucentBackground, True)
        status_row_layout = QHBoxLayout(self.status_row)
        status_row_layout.setContentsMargins(0, 0, 0, 0)
        status_row_layout.setSpacing(7)
        self.status_indicator = QLabel("●")
        self.status_indicator.setAlignment(Qt.AlignVCenter | Qt.AlignHCenter)
        self.status_indicator.setStyleSheet(f"color: {ACCENT}; font-size: 8px; border: none; background: transparent;")
        status_row_layout.addWidget(self.status_indicator)
        self.status_label = QLabel()
        self.status_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600; border: none; background: transparent;")
        status_row_layout.addWidget(self.status_label)
        self.status_row.hide()
        header_layout.addWidget(self.status_row)

        self.model_selector = QPushButton("Loading model…")
        self.model_selector.setCursor(Qt.PointingHandCursor)
        self.model_selector.setMinimumHeight(34)
        self.model_selector.setMinimumWidth(180)
        self.model_selector.setMaximumWidth(310)
        self.model_selector.setIcon(make_icon("chevron_down", TEXT_MUTED, 13))
        self.model_selector.setLayoutDirection(Qt.LeftToRight)
        self.model_selector.setStyleSheet(
            f"QPushButton {{ background: transparent; border: 1px solid {BORDER}; border-radius: 9px; "
            f"padding: 0 10px; color: {TEXT_MUTED}; font-size: 11px; font-weight: 600; text-align: left; }}"
            f"QPushButton:hover {{ background: {BG_HOVER}; border-color: {ACCENT_BORDER}; color: {TEXT}; }}"
        )
        self.model_selector.clicked.connect(self._show_model_menu)
        header_layout.addWidget(self.model_selector)
        workspace_layout.addWidget(header)

        self.chat_scroll = QScrollArea()
        self.chat_scroll.setObjectName("chatScroll")
        self.chat_scroll.setStyleSheet(f"QScrollArea#chatScroll {{ background: {BG_MAIN}; border: none; }}")
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chat_scroll.setAlignment(Qt.AlignHCenter)

        self.chat_container = QWidget()
        self.chat_container.setObjectName("chatContainer")
        self.chat_container.setMaximumWidth(1080)
        self.chat_container.setStyleSheet(f"background: {BG_MAIN};")
        self.chat_container_layout = QVBoxLayout(self.chat_container)
        self.chat_container_layout.setContentsMargins(40, 28, 40, 28)
        self.chat_container_layout.setSpacing(0)
        self.chat_container_layout.addStretch()

        self.chat_scroll.setWidget(self.chat_container)
        self.chat_scroll.verticalScrollBar().sliderMoved.connect(self._on_chat_user_scrolled)
        workspace_layout.addWidget(self.chat_scroll, 1)

        composer_area = QFrame()
        composer_area.setObjectName("composerArea")
        composer_area.setStyleSheet(f"QFrame#composerArea {{ background: {BG_MAIN}; border-top: 1px solid {BORDER}; }}")
        composer_layout = QVBoxLayout(composer_area)
        composer_layout.setContentsMargins(48, 12, 48, 18)
        composer_layout.setSpacing(8)

        self.composer_box = QFrame()
        self.composer_box.setObjectName("composerBox")
        self.composer_box.setStyleSheet(f"QFrame#composerBox {{ background: {BG_RAISED}; border: 1px solid {BORDER}; border-radius: 14px; }}")
        box_layout = QVBoxLayout(self.composer_box)
        box_layout.setContentsMargins(14, 10, 12, 10)
        box_layout.setSpacing(6)

        self.input = ComposerEdit()
        self.input.focus_changed.connect(self._on_composer_focus)
        self.input.setPlaceholderText("Message Nova…")
        self.input.setStyleSheet(f"QPlainTextEdit {{ color: {TEXT}; font-size: 15px; background: transparent; border: none; padding: 6px 3px; selection-background-color: {ACCENT_SOFT}; }}")
        self.input.submitted.connect(self._send)
        box_layout.addWidget(self.input)

        self.attachment_scroll = QScrollArea()
        self.attachment_scroll.setObjectName("attachmentCarousel")
        self.attachment_scroll.setWidgetResizable(True)
        self.attachment_scroll.setFrameShape(QFrame.NoFrame)
        self.attachment_scroll.setAttribute(Qt.WA_TranslucentBackground, True)
        self.attachment_scroll.viewport().setAutoFillBackground(False)
        self.attachment_scroll.viewport().setStyleSheet("background: transparent; border: none;")
        self.attachment_scroll.setFixedHeight(104)
        self.attachment_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.attachment_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.attachment_scroll.setStyleSheet(f"QScrollArea#attachmentCarousel {{ background: transparent; border: none; }} QScrollBar:horizontal {{ height: 6px; background: transparent; }} QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 3px; min-width: 24px; }} QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}")
        self.attachment_preview = QWidget()
        self.attachment_preview.setAttribute(Qt.WA_TranslucentBackground, True)
        self.attachment_preview.setAutoFillBackground(False)
        self.attachment_preview.setStyleSheet("background: transparent; border: none;")
        self.attachment_preview_layout = QHBoxLayout(self.attachment_preview)
        self.attachment_preview_layout.setContentsMargins(1, 2, 1, 5)
        self.attachment_preview_layout.setSpacing(8)
        self.attachment_scroll.setWidget(self.attachment_preview)
        self.attachment_scroll.hide()
        box_layout.insertWidget(0, self.attachment_scroll)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)

        add_btn = QPushButton()
        add_btn.setStyleSheet(f"QPushButton {{ background: transparent; border: none; }} QPushButton:hover {{ background: {BG_INPUT}; border-radius: 8px; }}")
        add_btn.setIcon(make_icon("plus", TEXT_MUTED, 18))
        add_btn.setFixedSize(32, 32)
        add_btn.setToolTip("Attach files")
        add_btn.clicked.connect(self._choose_attachments)
        controls.addWidget(add_btn)

        self.think_button = QPushButton("Think")
        self.think_button.setCheckable(True)
        self.think_button.setChecked(False)
        self.think_button.setEnabled(False)
        self.think_button.setToolTip("Checking whether this model supports reasoning…")
        self.think_button.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {TEXT_MUTED}; border: 1px solid {BORDER}; border-radius: 9px; padding: 0 12px; font-size: 11px; font-weight: 600; }}"
            f"QPushButton:checked {{ background: {ACCENT_SOFT}; color: {ACCENT_HOVER}; border-color: {ACCENT_BORDER}; }}"
            f"QPushButton:disabled {{ color: {TEXT_MUTED}; border-color: {BORDER}; }}"
        )
        self.think_button.setFixedHeight(32)
        self.think_button.toggled.connect(self._on_think_toggled)
        controls.addWidget(self.think_button)

        self.context_meter = ContextUsageMeter()
        self.context_meter.set_usage(0, max(1024, int(self._settings.get("context_window_tokens", "16384") or 16384) - 1536))
        controls.addWidget(self.context_meter)
        controls.addStretch()

        self.send_button = QPushButton()
        self.send_button.setStyleSheet(f"QPushButton {{ background: {ACCENT}; border: none; border-radius: 10px; }} QPushButton:hover {{ background: {ACCENT_HOVER}; }} QPushButton:pressed {{ background: {ACCENT_BORDER}; }} QPushButton:disabled {{ background: {BORDER}; }}")
        self.send_button.setIcon(make_icon("arrow_up", BG_MAIN, 17, 2.5))
        self.send_button.setFixedSize(34, 34)
        self.send_button.setToolTip("Send message")
        self.send_button.clicked.connect(self._send)
        controls.addWidget(self.send_button)
        box_layout.addLayout(controls)

        hint = QLabel("Enter to send · Shift+Enter for a new line")
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; border: none; background: transparent;")
        box_layout.addWidget(hint)
        composer_layout.addWidget(self.composer_box)
        workspace_layout.addWidget(composer_area)

        main_content.addWidget(workspace_page)
        main_content.setCurrentWidget(workspace_page)
        self.main_content_stack = main_content
        self._view_transition = None
        main_content.currentChanged.connect(self._animate_main_view)
        self.settings_page = None
        self.welcome_widget = None
        splitter.addWidget(main_content)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([248, 992])

    def _apply_theme(self):
        """Install Nova's shared desktop palette and restrained widget metrics."""
        apply_application_theme(QApplication.instance())

    def _refresh_model_labels(self):
        from model.capabilities import effort_label, supported_effort_levels
        wrapped = getattr(self.core, "brain", None)
        brain = getattr(wrapped, "brain", wrapped)
        model = str(getattr(brain, "model", "") or "model")
        remote = self._settings.get("provider") == "remote"
        if not remote and self._model_discovery_done and not self._installed_models:
            self.model_selector.setText("◈  No local models  ·  start Ollama  ▾")
            guidance = (
                "No local models were found.\n"
                "Install Ollama and start it, then pull a model, for example: ollama pull qwen2.5:3b.\n"
                "You can also configure a remote API provider in Settings."
            )
            if self._model_discovery_error:
                guidance += f"\n\nDetails: {self._model_discovery_error}"
            self.model_selector.setToolTip(guidance)
            return
        provider = "API" if remote else "LOCAL"
        levels = supported_effort_levels(self._model_capabilities)
        current_effort = effort_label(self._effort) if self._effort in levels else "Default"
        self.model_selector.setText(f"◈  {model}  ·  {provider}   /   {current_effort}  ▾")
        provider_name = "Remote API" if remote else "Local Ollama"
        self.model_selector.setToolTip(
            f"Provider: {provider_name}\nModel: {model}\n"
            f"Effort: {current_effort}\n\n{summarise_backend(self._settings)}"
        )

    def _apply_effort(self, name):
        from model.capabilities import supported_effort_levels
        levels = supported_effort_levels(self._model_capabilities)
        name = str(name or "").casefold()
        # NovaCode is an app-level preset; send the model-native high level.
        if name == "novacode":
            name = "high"
        if name not in levels:
            default = str(self._model_capabilities.get("default_effort") or "").casefold()
            name = default if default in levels else ("medium" if "medium" in levels else (levels[0] if levels else "off"))
        self._effort = name
        os.environ["NOVA_EFFORT"] = name
        setter = getattr(self.core, "set_effort", None)
        if callable(setter):
            try:
                setter(name)
            except Exception:
                pass
        for attr in ("effort", "thinking_effort", "reasoning_effort"):
            try:
                setattr(self.core, attr, name)
            except Exception:
                pass

    def _on_effort_changed(self, name):
        from model.capabilities import supported_effort_levels
        if name not in supported_effort_levels(self._model_capabilities):
            return
        self._effort = name
        self._settings["effort"] = name
        self._apply_effort(name)
        save_settings(self._settings)
        self._refresh_model_labels()

    def _model_capability_key(self, core):
        wrapped = getattr(core, "brain", None)
        brain = getattr(wrapped, "brain", wrapped)
        return (
            type(brain).__name__,
            str(getattr(brain, "model", "") or "").casefold(),
            str(getattr(brain, "base_url", "") or "").rstrip("/").casefold(),
        )

    def _refresh_thinking_control(self):
        if not hasattr(self, "think_button"):
            return
        supported = bool(self._model_capabilities.get("supports_thinking"))
        if not supported and self.think_button.isChecked():
            self.think_button.blockSignals(True)
            self.think_button.setChecked(False)
            self.think_button.blockSignals(False)
            self.thinking_enabled = False
            setter = getattr(self.core, "set_thinking_enabled", None)
            if callable(setter):
                setter(False)
        self.think_button.setEnabled(supported and not self.busy)
        if not supported:
            self.think_button.setToolTip(
                "Think is unavailable: this model has not advertised native reasoning support."
            )
        elif self._model_capabilities.get("summary_channel"):
            self.think_button.setToolTip("Enable this model's supported reasoning/summary channel.")
        else:
            self.think_button.setToolTip(
                "This model supports reasoning, but the provider may not return a user-facing summary."
            )

    def _apply_model_capabilities(self, core, capabilities):
        if core is not self.core:
            return
        from model.capabilities import supported_effort_levels
        capabilities = dict(capabilities or {})
        self._model_capabilities_status = "error" if capabilities.get("probe_error") else "ready"
        cache_key = self._model_capability_key(core)
        if capabilities.get("probe_error"):
            self._model_capability_cache.pop(cache_key, None)
        else:
            self._model_capability_cache[cache_key] = capabilities
        self._model_capabilities = capabilities
        capability_setter = getattr(getattr(core, "brain", None), "set_model_capabilities", None)
        if callable(capability_setter):
            try:
                capability_setter(capabilities)
            except Exception:
                pass
        levels = supported_effort_levels(capabilities)
        preferred = str(self._settings.get("effort") or self._effort).casefold()
        if preferred == "novacode" and "high" in levels:
            preferred = "high"
        default = str(capabilities.get("default_effort") or "").casefold()
        # Missing levels and failed probes mean "unknown", not "off". Keep
        # the user's persisted preference intact until a model advertises a
        # concrete set of supported effort values.
        if levels and not capabilities.get("probe_error"):
            self._effort = preferred if preferred in levels else (
                default if default in levels else ("medium" if "medium" in levels else levels[0])
            )
            self._settings["effort"] = self._effort
            self._apply_effort(self._effort)
            save_settings(self._settings)
        else:
            self._effort = preferred
        self._refresh_thinking_control()
        self._refresh_model_labels()

    def _on_model_capabilities_ready(self, core, capabilities):
        key = self._model_capability_key(core)
        value = dict(capabilities or {})
        if value.get("probe_error"):
            self._model_capability_cache.pop(key, None)
            attempts = getattr(self, "_model_capability_retry_counts", {})
            attempts[key] = attempts.get(key, 0) + 1
            self._model_capability_retry_counts = attempts
            if core is self.core and attempts[key] <= 3:
                # Transient startup/network failures must not leave Think
                # disabled until a manual model switch or application restart.
                QTimer.singleShot(
                    1500,
                    lambda current=core, current_key=key:
                        self._retry_model_capability_probe(current, current_key),
                )
        else:
            self._model_capability_cache[key] = value
            getattr(self, "_model_capability_retry_counts", {}).pop(key, None)
        if core is self.core:
            self._apply_model_capabilities(core, value)

    def _retry_model_capability_probe(self, core, key):
        if core is not self.core or key != self._model_capability_key(core):
            return
        if key in self._model_capability_cache:
            return
        self._probe_model_capabilities()

    def _probe_model_capabilities(self):
        core = self.core
        if core is None:
            return
        key = self._model_capability_key(core)
        self._model_capabilities = {}
        self._model_capabilities_status = "loading"
        self._refresh_thinking_control()
        cached = self._model_capability_cache.get(key)
        if cached is not None and cached.get("probe_error"):
            self._model_capability_cache.pop(key, None)
            cached = None
        if cached is not None:
            self._apply_model_capabilities(core, cached)
            return
        worker = ModelCapabilityWorker(core, self)
        self._model_capability_workers.add(worker)
        worker.capabilities_ready.connect(self._on_model_capabilities_ready)
        worker.finished.connect(
            lambda current=worker: self._model_capability_workers.discard(current)
        )
        worker.start()

    def _on_think_toggled(self, checked):
        supported = bool(self._model_capabilities.get("supports_thinking"))
        if checked and not supported:
            self.think_button.blockSignals(True)
            self.think_button.setChecked(False)
            self.think_button.blockSignals(False)
            return
        setter = getattr(self.core, "set_thinking_enabled", None)
        enabled = bool(setter(checked)) if callable(setter) else False
        self.thinking_enabled = enabled
        if enabled != bool(checked):
            self.think_button.blockSignals(True)
            self.think_button.setChecked(enabled)
            self.think_button.blockSignals(False)

    def _animate_status(self):
        if not self.busy:
            self._status_timer.stop()
            return
        self._status_phase = (self._status_phase + 1) % 4
        self.status_indicator.setStyleSheet(
            f"color: {ACCENT}; font-size: 8px; border: none; background: transparent;"
        )
        # Animate the trailing dots so the chip visibly keeps working even
        # when no new events arrive for a while.
        base = self._activity_text or "Working"
        self.status_label.setText(base + "." * (self._status_phase % 3 + 1))

    def _restore_core_memory(self, chat_id):
        messages = self.chat_store.get_messages(chat_id)
        restore_context = getattr(self.chat_store, "get_conversation_context", None)
        saved_context = restore_context(chat_id) if callable(restore_context) else []
        restore_state = getattr(self.chat_store, "get_execution_state", None)
        saved_state = restore_state(chat_id) if callable(restore_state) else {}
        # A core may be reused while the user changes chats. Always replace
        # the previous chat's execution state, including when the new chat has
        # no saved state, so a completed task cannot leak across conversations.
        self.core.execution_state = {
            "last_plan": None,
            "verified_tools": [],
            "last_verified": None,
            "last_run_state": None,
        }
        if isinstance(saved_state, dict):
            self.core.execution_state.update(saved_state)
        if saved_context:
            # Tool calls/results and provider-specific fields are part of the
            # conversation, not disposable UI events. Restore them verbatim.
            self.core.short_memory.messages = [
                dict(item) for item in saved_context if isinstance(item, dict)
            ][-self.core.short_memory.limit:]
        else:
            # Backward-compatible migration path for chats created before
            # complete conversation context was persisted.
            self.core.short_memory.messages = [
                {"role": item["role"], "content": item.get("context") or item["content"]}
                for item in messages
                if item.get("role") in {"user", "assistant"}
            ][-self.core.short_memory.limit:]
        return messages

    def _persist_core_memory(self):
        if not self.current_chat_id:
            return
        save_context = getattr(self.chat_store, "save_conversation_context", None)
        if callable(save_context):
            messages = getattr(getattr(self.core, "short_memory", None), "messages", [])
            if isinstance(messages, list):
                save_context(self.current_chat_id, messages)
        save_state = getattr(self.chat_store, "save_execution_state", None)
        execution_state = getattr(self.core, "execution_state", None)
        if callable(save_state) and isinstance(execution_state, dict):
            save_state(self.current_chat_id, execution_state)

    def _filter_chat_history(self, text):
        needle = str(text or "").strip().casefold()
        for row in range(self.chat_list.count()):
            item = self.chat_list.item(row)
            item.setHidden(bool(needle and needle not in item.text().casefold()))

    def _refresh_chat_history(self):
        self.chat_list.blockSignals(True)
        self.chat_list.clear()
        for chat in self.chat_store.list_chats():
            item = QListWidgetItem(chat["title"])
            item.setToolTip(chat["title"])
            item.setSizeHint(QSize(0, 40))
            item.setData(Qt.UserRole, chat["id"])
            self.chat_list.addItem(item)
            if chat["id"] == self.current_chat_id:
                self.chat_list.setCurrentItem(item)
        self.chat_list.blockSignals(False)
        self._filter_chat_history(self.chat_search.text())
        self._refresh_model_labels()

    def _sync_active_agent_session(self):
        sessions = getattr(self, "_agent_sessions", None)
        index = getattr(self, "_active_agent_index", -1)
        if isinstance(sessions, list) and 0 <= index < len(sessions):
            sessions[index]["core"] = self.core
            sessions[index]["chat_id"] = self.current_chat_id
            sessions[index]["attachments"] = list(getattr(self, "attachments", []) or [])

    def _on_agent_tab_changed(self, index):
        if self._changing_agent_tabs or not (0 <= index < len(self._agent_sessions)):
            return
        if self.busy:
            self.agent_tabs.blockSignals(True)
            self.agent_tabs.setCurrentIndex(self._active_agent_index)
            self.agent_tabs.blockSignals(False)
            return
        self._sync_active_agent_session()
        self._active_agent_index = index
        session = self._agent_sessions[index]
        self.core = session["core"]
        self.current_chat_id = session["chat_id"]
        self.attachments = list(session.get("attachments", []))
        self.thinking_panel = None
        self.streaming_message = None
        self._refresh_attachment_preview()
        self._refresh_chat_history()
        self._render_current_chat()
        self._probe_model_capabilities()

    def _install_agent_tab_close_button(self, index):
        """Install a close control with a real inset from the tab's right edge.

        QTabBar positions a right-side tab button against the edge of the tab.
        A wrapper reserves an explicit 8px trailing gutter so the visible ×
        never touches the tab border, regardless of the active Qt style.
        """
        container = QWidget(self.agent_tab_bar)
        container.setObjectName("agentTabCloseContainer")
        container.setFixedSize(28, 24)

        container_layout = QHBoxLayout(container)
        container_layout.setContentsMargins(0, 2, 8, 2)
        container_layout.setSpacing(0)

        button = QToolButton(container)
        button.setObjectName("agentTabCloseButton")
        button.setText("×")
        button.setCursor(Qt.PointingHandCursor)
        button.setFixedSize(20, 20)
        button.setFocusPolicy(Qt.NoFocus)
        button.setStyleSheet(
            f"QToolButton {{ color: {TEXT_MUTED}; background: transparent; border: none; "
            f"border-radius: 6px; font-size: 16px; font-weight: 500; padding: 0px; }}"
            f"QToolButton:hover {{ color: {TEXT}; background: {BG_HOVER}; }}"
        )
        container_layout.addWidget(button)
        button.clicked.connect(
            lambda checked=False, control=button: self._close_agent_tab(
                self.agent_tab_bar.tabAt(
                    control.mapTo(self.agent_tab_bar, control.rect().center())
                )
            )
        )
        self.agent_tab_bar.setTabButton(index, QTabBar.RightSide, container)

    def _new_agent_tab(self):
        if self.busy:
            return
        self._sync_active_agent_session()
        access = self.core.get_access()
        apply_to_environment(self._settings)
        core = self._create_core()
        core.set_access(**access)
        if hasattr(core, "set_effort"):
            core.set_effort(self._effort)
        # A tab is an empty agent session, not a persisted conversation.
        # The chat row is created only when its first message is sent.
        chat_id = None
        self._agent_tab_counter += 1
        title = f"Agent {self._agent_tab_counter}"
        self._agent_sessions.append({
            "id": uuid.uuid4().hex,
            "title": title,
            "core": core,
            "chat_id": chat_id,
            "attachments": [],
        })
        self._changing_agent_tabs = True
        self.agent_tabs.blockSignals(True)
        self.agent_tabs.addTab(QWidget(), title)
        self._install_agent_tab_close_button(self.agent_tabs.count() - 1)
        self.agent_tabs.setCurrentIndex(len(self._agent_sessions) - 1)
        self.agent_tabs.blockSignals(False)
        self._changing_agent_tabs = False
        self._active_agent_index = len(self._agent_sessions) - 1
        self.core = core
        self.current_chat_id = chat_id
        self.attachments = []
        self._refresh_attachment_preview()
        self._refresh_chat_history()
        self._render_current_chat()
        self._probe_model_capabilities()

    def _close_agent_tab(self, index):
        if len(self._agent_sessions) <= 1 or not (0 <= index < len(self._agent_sessions)):
            return
        if self.busy and index == self._active_agent_index:
            return
        self._sync_active_agent_session()
        self._changing_agent_tabs = True
        self.agent_tabs.blockSignals(True)
        self.agent_tab_bar.blockSignals(True)
        self.agent_tabs.removeTab(index)
        self._agent_sessions.pop(index)
        if index < self._active_agent_index:
            self._active_agent_index -= 1
        elif index == self._active_agent_index:
            self._active_agent_index = min(index, len(self._agent_sessions) - 1)
        self.agent_tabs.setCurrentIndex(self._active_agent_index)
        self.agent_tab_bar.blockSignals(False)
        self.agent_tabs.blockSignals(False)
        self._changing_agent_tabs = False
        session = self._agent_sessions[self._active_agent_index]
        self.core = session["core"]
        self.current_chat_id = session["chat_id"]
        self.attachments = list(session.get("attachments", []))
        self._refresh_attachment_preview()
        self._refresh_chat_history()
        self._render_current_chat()
        self._probe_model_capabilities()

    def _on_agent_tab_moved(self, from_index, to_index):
        if from_index == to_index:
            return
        session = self._agent_sessions.pop(from_index)
        self._agent_sessions.insert(to_index, session)
        self._active_agent_index = self.agent_tab_bar.currentIndex()

    def _on_chat_selected(self, item):
        if self.busy:
            return
        chat_id = item.data(Qt.UserRole)
        if not chat_id or chat_id == self.current_chat_id:
            return
        
        access = self.core.get_access()
        apply_to_environment(self._settings)
        self.core = self._create_core()
        self.core.set_access(**access)
        self._apply_effort(self._effort)
        self.current_chat_id = str(chat_id)
        self._restore_core_memory(self.current_chat_id)
        self.input.setPlaceholderText("Message Nova…")
        self._context_full = False
        self._set_context_usage(0, max(1024, int(self._settings.get("context_window_tokens", "16384") or 16384) - 1536))
        self._sync_active_agent_session()
        self._refresh_model_labels()
        self._render_current_chat()
        self._probe_model_capabilities()

    def _new_chat(self):
        if self.busy:
            return
        self._context_full = False
        self.input.setPlaceholderText("Message Nova…")
        access = self.core.get_access()
        apply_to_environment(self._settings)
        self.core = self._create_core()
        self.core.set_access(**access)
        self._apply_effort(self._effort)
        self.current_chat_id = None
        self.core.short_memory.messages = []
        self._set_context_usage(0, max(1024, int(self._settings.get("context_window_tokens", "16384") or 16384) - 1536))
        self._sync_active_agent_session()
        self._refresh_model_labels()
        self._refresh_chat_history()
        self._render_current_chat()
        self._probe_model_capabilities()

    def _hide_welcome(self):
        widget = getattr(self, "welcome_widget", None)
        if widget is None:
            return
        self.chat_container_layout.removeWidget(widget)
        widget.hide()
        widget.deleteLater()
        self.welcome_widget = None

    def _on_welcome_suggestion(self, text):
        self.input.setPlainText(text)
        self.input.setFocus()

    def _render_current_chat(self):
        # These widgets belong to the previously rendered transcript. Clear the
        # references before scheduling their Qt widgets for deletion so later
        # stream events cannot append into a detached panel or message.
        self.thinking_panel = None
        self.streaming_message = None
        self.task_plan_panel = None
        self.activity_panel = None
        self.welcome_widget = None
        messages = self._restore_core_memory(self.current_chat_id) if self.current_chat_id else []
        while self.chat_container_layout.count():
            item = self.chat_container_layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
                
        for item in messages:
            widget = MessageWidget(
                item["role"], item["content"],
                attachments=item.get("attachments") or [],
                font_size=int(self._settings.get("assistant_font_size", "19") or 19),
            )
            self.chat_container_layout.addWidget(widget)
            
        plan = getattr(self.core, "execution_state", {}).get("last_plan")
        has_plan = isinstance(plan, dict) and bool(plan.get("steps"))
        if not messages and not has_plan:
            welcome = WelcomeWidget()
            welcome.suggestion_selected.connect(self._on_welcome_suggestion)
            self.welcome_widget = welcome
            self.chat_container_layout.addWidget(welcome)
        self.chat_container_layout.addStretch()
        if has_plan:
            self._insert_task_plan_panel().set_plan(plan)
        self._scroll_chat_to_bottom()
        self._refresh_context_meter()

    def _add_message(self, role, text, attachments=None):
        self._hide_welcome()
        stretch = self.chat_container_layout.takeAt(self.chat_container_layout.count() - 1)
        widget = MessageWidget(role, text, attachments=attachments, font_size=int(self._settings.get("assistant_font_size", "19") or 19))
        self.chat_container_layout.addWidget(widget)
        if stretch:
            self.chat_container_layout.addItem(stretch)
        self._scroll_chat_to_bottom(force=True)

    def _clear_activity_panel(self):
        if self.activity_panel is not None:
            self.chat_container_layout.removeWidget(self.activity_panel)
            self.activity_panel.deleteLater()
            self.activity_panel = None

    def _insert_activity_panel(self):
        if self.activity_panel is not None:
            return self.activity_panel
        self._hide_welcome()
        stretch = self.chat_container_layout.takeAt(self.chat_container_layout.count() - 1)
        self.activity_panel = ActivityTimelineWidget()
        self.chat_container_layout.addWidget(self.activity_panel)
        if stretch:
            self.chat_container_layout.addItem(stretch)
        return self.activity_panel

    def _clear_task_plan_panel(self):
        if self.task_plan_panel is not None:
            self.chat_container_layout.removeWidget(self.task_plan_panel)
            self.task_plan_panel.deleteLater()
            self.task_plan_panel = None

    def _insert_task_plan_panel(self):
        if self.task_plan_panel is not None:
            return self.task_plan_panel
        self._hide_welcome()
        stretch = self.chat_container_layout.takeAt(self.chat_container_layout.count() - 1)
        self.task_plan_panel = TaskPlanWidget()
        self.chat_container_layout.addWidget(self.task_plan_panel)
        if stretch:
            self.chat_container_layout.addItem(stretch)
        return self.task_plan_panel

    def _insert_thinking_panel(self):
        self._hide_welcome()
        stretch = self.chat_container_layout.takeAt(self.chat_container_layout.count() - 1)
        panel = ThinkingPanel()
        self.chat_container_layout.addWidget(panel)
        if stretch:
            self.chat_container_layout.addItem(stretch)
        self._scroll_chat_to_bottom()
        return panel

    def _ensure_streaming_message(self):
        if self.streaming_message is not None:
            return self.streaming_message
        self._hide_welcome()
        stretch = self.chat_container_layout.takeAt(self.chat_container_layout.count() - 1)
        self.streaming_message = StreamingMessageWidget(font_size=int(self._settings.get("assistant_font_size", "19") or 19))
        self.chat_container_layout.addWidget(self.streaming_message)
        if stretch:
            self.chat_container_layout.addItem(stretch)
        self._scroll_chat_to_bottom()
        return self.streaming_message

    def _discard_streaming_message(self):
        if self.streaming_message is not None:
            self.chat_container_layout.removeWidget(self.streaming_message)
            self.streaming_message.deleteLater()
            self.streaming_message = None

    def _animate_entrance(self, widget):
        """Fade a newly added chat widget in gently."""
        effect = QGraphicsOpacityEffect(widget)
        effect.setOpacity(0.0)
        widget.setGraphicsEffect(effect)
        animation = QPropertyAnimation(effect, b"opacity", self)
        animation.setDuration(180)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.setEasingCurve(QEasingCurve.OutCubic)
        animation.finished.connect(lambda target=widget: target.setGraphicsEffect(None))
        self._entrance_animations.add(animation)
        animation.finished.connect(lambda anim=animation: self._entrance_animations.discard(anim))
        animation.start()

    def _insert_typing_indicator(self):
        self._discard_typing_indicator()
        self._hide_welcome()
        indicator = TypingIndicator()
        stretch = self.chat_container_layout.takeAt(self.chat_container_layout.count() - 1)
        self.chat_container_layout.addWidget(indicator)
        if stretch:
            self.chat_container_layout.addItem(stretch)
        self._typing_indicator = indicator
        self._animate_entrance(indicator)
        self._scroll_chat_to_bottom()
        return indicator

    def _discard_typing_indicator(self):
        indicator = getattr(self, "_typing_indicator", None)
        if indicator is not None:
            indicator.stop()
            self.chat_container_layout.removeWidget(indicator)
            indicator.deleteLater()
            self._typing_indicator = None

    def _on_chat_user_scrolled(self):
        bar = self.chat_scroll.verticalScrollBar()
        self._stick_to_bottom = bar.value() >= bar.maximum() - 80

    def _scroll_chat_to_bottom(self, force=False):
        if force:
            self._stick_to_bottom = True
        if not self._stick_to_bottom or self._scroll_pending:
            return
        self._scroll_pending = True
        bar = self.chat_scroll.verticalScrollBar()

        def _apply():
            self._scroll_pending = False
            bar.setValue(bar.maximum())

        QTimer.singleShot(50, _apply)

    def _start_model_discovery(self):
        worker = getattr(self, "_model_discovery_worker", None)
        if worker is not None and worker.isRunning():
            return
        worker = ModelDiscoveryWorker(self)
        self._model_discovery_worker = worker
        worker.models_ready.connect(self._on_models_discovered)
        worker.discovery_failed.connect(self._on_model_discovery_failed)
        worker.finished.connect(lambda current=worker: self._on_model_discovery_finished(current))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _start_remote_model_discovery(self):
        worker = self._remote_model_discovery_worker
        if worker is not None and worker.isRunning():
            return
        try:
            profiles = json.loads(self._settings.get("remote_models", "[]") or "[]")
        except (TypeError, ValueError):
            profiles = []
        worker = RemoteModelDiscoveryWorker(profiles, self)
        self._remote_model_discovery_worker = worker
        worker.catalogs_ready.connect(self._on_remote_models_discovered)
        worker.finished.connect(lambda current=worker: self._on_remote_model_discovery_finished(current))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_remote_models_discovered(self, catalogs):
        self._remote_model_catalog = dict(catalogs or {})
        self._refresh_model_labels()

    def _on_remote_model_discovery_finished(self, worker):
        if self._remote_model_discovery_worker is worker:
            self._remote_model_discovery_worker = None

    def _on_model_discovery_failed(self, error):
        self._model_discovery_error = str(error)
        self._installed_models = []

    def _on_models_discovered(self, models):
        self._installed_models = list(models or [])
        self._refresh_model_labels()

    def _on_model_discovery_finished(self, worker):
        self._model_discovery_done = True
        if self._model_discovery_worker is worker:
            self._model_discovery_worker = None
        self._refresh_model_labels()

    def _toggle_sidebar(self):
        self._sidebar_collapsed = not self._sidebar_collapsed
        collapsing = self._sidebar_collapsed
        self._settings["sidebar_collapsed"] = "true" if collapsing else "false"
        save_settings(self._settings)
        was_visible = self.sidebar.isVisible()
        current_width = self.sidebar.width() if was_visible else 0
        self.sidebar.setMinimumWidth(0)
        self.sidebar.setVisible(True)
        if self._sidebar_animation is not None:
            self._sidebar_animation.stop()
        animation = QPropertyAnimation(self.sidebar, b"maximumWidth", self)
        animation.setDuration(240)
        animation.setEasingCurve(QEasingCurve.InOutCubic)
        animation.setStartValue(current_width)
        animation.setEndValue(0 if collapsing else 248)
        if not collapsing:
            self.sidebar.setMaximumWidth(current_width)
        def finish():
            if collapsing:
                self.sidebar.setVisible(False)
                self.sidebar.setMaximumWidth(280)
            else:
                self.sidebar.setMinimumWidth(236)
                self.sidebar.setMaximumWidth(280)
        animation.finished.connect(finish)
        self._sidebar_animation = animation
        animation.start()

    def _show_model_menu(self, anchor=None):
        if self.busy:
            return
        menu = QMenu(self)
        menu.setMinimumWidth(430)
        menu.setStyleSheet(f"""
            QMenu {{ background: {BG_PANEL}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 10px; padding: 7px; }}
            QMenu::item {{ padding: 8px 12px; border-radius: 6px; }}
            QMenu::item:selected {{ background: {BG_HOVER}; color: {TEXT}; }}
            QMenu::separator {{ height: 1px; background: {BORDER}; margin: 5px 8px; }}
        """)
        remote = self._settings.get("provider") == "remote"
        
        installed = list(getattr(self, "_installed_models", []) or [])
        current = str(getattr(getattr(self.core, "brain", None), "model", "")).strip()
        if current and not remote and current not in installed:
            installed.insert(0, current)

        search_action = QWidgetAction(menu)
        search_box = QLineEdit()
        search_box.setPlaceholderText("Search models…")
        search_box.setClearButtonEnabled(True)
        search_box.setStyleSheet(f"QLineEdit {{ background: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 11px; min-width: 300px; }}")
        search_action.setDefaultWidget(search_box)
        menu.addAction(search_action)
        menu.addSection("INSTALLED LOCAL MODELS")
        searchable_actions = []
        searchable_groups = []
        for name in sorted(set(installed), key=str.casefold):
            action = menu.addAction(("✓  " if (not remote and name == current) else "    ") + name)
            action.triggered.connect(lambda _, n=name: self._select_model(n))
            searchable_actions.append((action, name))

        try:
            remote_profiles = json.loads(self._settings.get("remote_models", "[]") or "[]")
        except (TypeError, ValueError):
            remote_profiles = []
        remote_profiles = [item for item in remote_profiles if isinstance(item, dict) and item.get("model")]
        if remote_profiles:
            menu.addSection("SAVED REMOTE MODELS")
            active_remote = str(self._settings.get("active_remote_model_id", "") or "")
            for profile in remote_profiles:
                profile_id = str(profile.get("id", ""))
                model_name = str(profile.get("model", ""))
                display_name = str(profile.get("name") or model_name or "Remote model")
                submenu = menu.addMenu(display_name)
                available_remote = list(self._remote_model_catalog.get(profile_id, []) or [])
                if model_name and model_name not in available_remote:
                    available_remote.insert(0, model_name)
                for available_model in available_remote:
                    action = submenu.addAction(
                        ("✓  " if remote and profile_id == active_remote and available_model == model_name else "    ")
                        + available_model
                    )
                    action.triggered.connect(
                        lambda _, pid=profile_id, model=available_model: self._select_remote_model(pid, model)
                    )
                    searchable_actions.append((action, display_name + " " + available_model))
                if not available_remote:
                    action = submenu.addAction("No model catalog available")
                    action.setEnabled(False)
                searchable_groups.append((submenu, display_name, available_remote))
        def filter_model_actions(query):
            needle = query.strip().casefold()
            for action, label in searchable_actions:
                action.setVisible(not needle or needle in label.casefold())
            for submenu, display_name, model_names in searchable_groups:
                group_match = not needle or needle in display_name.casefold() or any(
                    needle in model_name.casefold() for model_name in model_names
                )
                submenu.menuAction().setVisible(group_match)
        search_box.textChanged.connect(filter_model_actions)
        menu.aboutToShow.connect(search_box.setFocus)

        from model.capabilities import effort_label, supported_effort_levels
        levels = supported_effort_levels(self._model_capabilities)
        if levels:
            menu.addSeparator()
            effort_action = QWidgetAction(menu)
            effort_panel = QWidget(menu)
            effort_panel.setAttribute(Qt.WA_TranslucentBackground, True)
            effort_panel.setAutoFillBackground(False)
            effort_panel.setStyleSheet("background: transparent; border: none;")
            effort_layout = QVBoxLayout(effort_panel)
            effort_layout.setContentsMargins(14, 8, 14, 12)
            effort_layout.setSpacing(7)
            effort_head = QHBoxLayout()
            effort_title = QLabel("EFFORT")
            effort_title.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
            effort_head.addWidget(effort_title)
            effort_head.addStretch(1)
            current_value = self._effort if self._effort in levels else levels[0]
            current_effort = QLabel(effort_label(current_value))
            current_effort.setStyleSheet(f"color: {ACCENT}; font-weight: 700;")
            effort_head.addWidget(current_effort)
            effort_layout.addLayout(effort_head)
            popup_effort = EffortSelector(levels=levels)
            popup_effort.set_value(current_value)
            popup_effort.changed.connect(self._on_effort_changed)
            popup_effort.changed.connect(lambda value: current_effort.setText(effort_label(value)))
            popup_effort.changed.connect(self._refresh_model_labels)
            effort_layout.addWidget(popup_effort)
            effort_action.setDefaultWidget(effort_panel)
            menu.addAction(effort_action)
        else:
            menu.addSection("EFFORT")
            capability_status = getattr(self, "_model_capabilities_status", "loading")
            if capability_status == "loading":
                message = "Checking this model's supported effort levels…"
            elif capability_status == "error":
                message = "Could not verify this model's effort capabilities"
            else:
                message = "This model does not publish adjustable effort levels"
            unavailable = menu.addAction(message)
            unavailable.setEnabled(False)
            if capability_status == "error":
                unavailable.setToolTip(str(self._model_capabilities.get("probe_error") or "Capability lookup failed."))
        menu.addSeparator()
        menu.addAction("Refresh local models").triggered.connect(self._start_model_discovery)
        menu.addAction("Refresh remote model catalogs").triggered.connect(self._start_remote_model_discovery)
        menu.addAction("API & model settings…").triggered.connect(self._open_model_settings)
        noviqx_label = "NoviqX GitHub App…" + (
            "  ✓" if noviqx_is_configured() else "  (not set up)"
        )
        menu.addAction(noviqx_label).triggered.connect(self._open_noviqx_settings)
        anchor = anchor or self.model_selector
        menu.ensurePolished()
        menu.adjustSize()
        menu.setWindowOpacity(0.94)
        menu_fade = QPropertyAnimation(menu, b"windowOpacity", menu)
        menu_fade.setDuration(125)
        menu_fade.setStartValue(0.94)
        menu_fade.setEndValue(1.0)
        menu_fade.setEasingCurve(QEasingCurve.OutCubic)
        menu.aboutToShow.connect(menu_fade.start)
        self._model_menu_animation = menu_fade
        anchor_top = anchor.mapToGlobal(QPoint(0, 0))
        desired = QPoint(anchor_top.x(), anchor_top.y() - menu.sizeHint().height())
        screen = QApplication.screenAt(anchor_top)
        if screen is not None:
            available = screen.availableGeometry()
            x = max(available.left(), min(desired.x(), available.right() - menu.sizeHint().width() + 1))
            y = max(available.top(), desired.y())
            desired = QPoint(x, y)
        menu.exec(desired)

    def _select_remote_model(self, profile_id, model_name=None):
        if self.busy:
            return
        try:
            profiles = json.loads(self._settings.get("remote_models", "[]") or "[]")
        except (TypeError, ValueError):
            profiles = []
        profile = next((item for item in profiles if isinstance(item, dict) and str(item.get("id", "")) == str(profile_id)), None)
        if profile is None:
            return
        if model_name:
            profile["model"] = str(model_name)
            self._settings["remote_models"] = json.dumps(profiles, ensure_ascii=False)
        self._settings["provider"] = "remote"
        self._settings["active_remote_model_id"] = str(profile_id)
        self._settings["api_base_url"] = str(profile.get("base_url", ""))
        self._settings["api_model"] = str(profile.get("model", ""))
        self._settings["api_key"] = str(profile.get("api_key", ""))
        save_settings(self._settings)
        apply_to_environment(self._settings)
        if self._rebuild_core():
            self._refresh_model_labels()
            self._render_current_chat()
            self._probe_model_capabilities()

    def _select_model(self, name):
        if self.busy or not name:
            return
        if self._settings.get("provider") == "remote":
            self._settings["provider"] = "local"
        self._settings["local_model"] = name
        apply_to_environment(self._settings)
        save_settings(self._settings)
        if self._rebuild_core():
            self._refresh_model_labels()
            self._render_current_chat()
            self._probe_model_capabilities()

    def _open_model_settings(self):
        if self.busy:
            return
        if self.settings_page is None:
            page = ModelSettingsDialog(self._settings, getattr(self, "_installed_models", []), self)
            page.setModal(False)
            page.setWindowFlags(Qt.Widget)
            page.setMinimumSize(0, 0)
            page.setMaximumSize(16777215, 16777215)
            page.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            page.saved.connect(self._apply_model_settings)
            page.cancelled.connect(self._close_model_settings)
            self.settings_page = page
            self.main_content_stack.addWidget(page)
        self.main_content_stack.setCurrentWidget(self.settings_page)

    def _animate_main_view(self, index):
        """Use a short, non-blocking fade when switching Workspace/Settings."""
        stack = getattr(self, "main_content_stack", None)
        if stack is None or index < 0:
            return
        widget = stack.widget(index)
        if widget is None:
            return
        effect = QGraphicsOpacityEffect(widget)
        effect.setOpacity(0.72)
        widget.setGraphicsEffect(effect)
        animation = QPropertyAnimation(effect, b"opacity", self)
        animation.setDuration(170)
        animation.setStartValue(0.72)
        animation.setEndValue(1.0)
        animation.setEasingCurve(QEasingCurve.OutCubic)
        animation.finished.connect(lambda target=widget: target.setGraphicsEffect(None))
        self._view_transition = animation
        animation.start()

    def _close_model_settings(self):
        if hasattr(self, "main_content_stack"):
            self.main_content_stack.setCurrentWidget(self.workspace_page)

    def _apply_model_settings(self, values):
        if not isinstance(values, dict):
            return
        save_settings(values)
        self._settings.update(values)
        self._remote_model_catalog = {}
        apply_to_environment(self._settings)
        if self._rebuild_core():
            self._refresh_model_labels()
            self._probe_model_capabilities()
        self._render_current_chat()
        self._close_model_settings()

    def _open_noviqx_settings(self):
        """Re-open the NoviqX setup wizard from the Settings menu.

        Always re-runs the connection test on save, so a user fixing a typo
        (wrong App ID, regenerated .pem) gets immediate confirmation. The
        wizard is opened with allow_dismiss=True for parity with first run,
        though 'Never show this again' from here is effectively a no-op
        because we are already in user-initiated mode.
        """
        from ui.noviqx_setup_wizard import NoviqXSetupWizard
        wizard = NoviqXSetupWizard(self, allow_dismiss=True)
        wizard.exec()

    def _choose_attachments(self):
        if self.busy:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Attach files", "", "All files (*)")
        changed = False
        for path in paths:
            path = os.path.abspath(path)
            if path not in self.attachments:
                self.attachments.append(path)
                changed = True
        if changed:
            self._refresh_attachment_preview()

    def _refresh_attachment_preview(self):
        """Render removable file chips for files waiting to be sent."""
        if not hasattr(self, "attachment_preview_layout"):
            return
        while self.attachment_preview_layout.count():
            item = self.attachment_preview_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.attachment_scroll.setVisible(bool(self.attachments))
        for index, path in enumerate(self.attachments):
            card = QFrame()
            card.setObjectName("attachmentCard")
            card.setFixedSize(132, 96)
            card.setStyleSheet(f"QFrame#attachmentCard {{ background: {BG_INPUT}; border: 1px solid {BORDER}; border-radius: 10px; }}")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(9, 7, 8, 7)
            layout.setSpacing(3)

            top = QHBoxLayout()
            top.setContentsMargins(0, 0, 0, 0)
            file_icon = QLabel("▤")
            file_icon.setStyleSheet(f"color: {ACCENT}; font-size: 17px; border: none; background: transparent;")
            top.addWidget(file_icon)
            top.addStretch(1)
            remove = QToolButton()
            remove.setText("×")
            remove.setToolTip(f"Remove {os.path.basename(path)}")
            remove.setCursor(Qt.PointingHandCursor)
            remove.setFixedSize(20, 20)
            remove.setStyleSheet(f"QToolButton {{ color: {TEXT_MUTED}; background: transparent; border: none; font-size: 16px; }} QToolButton:hover {{ color: {TEXT}; background: {BORDER}; border-radius: 5px; }}")
            remove.clicked.connect(lambda checked=False, item_path=path: self._remove_attachment(item_path))
            top.addWidget(remove)
            layout.addLayout(top)

            filename = os.path.basename(path) or path
            name = QLabel(filename)
            name.setWordWrap(True)
            name.setMaximumHeight(34)
            name.setStyleSheet(f"color: {TEXT}; font-size: 10px; border: none; background: transparent;")
            name.setToolTip(path)
            layout.addWidget(name)
            try:
                size_text = format_bytes(os.path.getsize(path))
            except OSError:
                size_text = "Unavailable"
            size = QLabel(size_text)
            size.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 9px; border: none; background: transparent;")
            layout.addWidget(size)
            self.attachment_preview_layout.addWidget(card)
        self.attachment_preview_layout.addStretch(1)

    def _remove_attachment(self, path):
        if path in self.attachments:
            self.attachments.remove(path)
            self._refresh_attachment_preview()

    def _attachment_context(self, paths):
        parts = []
        for path in paths:
            name = os.path.basename(path)
            try:
                size = os.path.getsize(path)
                size_text = format_bytes(size)
            except OSError:
                parts.append(f"[Attached File: {name} (unavailable) | path: {path}]")
                continue
            parts.append(f"[Attached File: {name} ({size_text}) | path: {path}]")
        return "\n\n".join(parts)

    def _on_composer_focus(self, focused):
        border = ACCENT_BORDER if focused else BORDER
        self.composer_box.setStyleSheet(
            f"QFrame#composerBox {{ background: {BG_RAISED}; border: 1px solid {border}; border-radius: 14px; }}"
        )

    def _send(self):
        if getattr(self, "_context_full", False):
            QMessageBox.information(self, "Context window full", "This chat has reached its context limit. Start a new chat to continue.")
            return
        if self.busy:
            self._stop_generation()
            return
        user_text = self.input.toPlainText().strip()
        attachments = list(self.attachments)
        if not user_text and not attachments:
            return

        attachment_context = self._attachment_context(attachments) if attachments else ""
        message = f"{user_text}\n\n{attachment_context}" if attachment_context else user_text

        self.input.clear()
        self.attachments.clear()
        self._refresh_attachment_preview()
        created_new_chat = not self.current_chat_id
        if created_new_chat:
            self.current_chat_id = self.chat_store.create_chat()
            self._sync_active_agent_session()
        self._add_message("user", user_text, attachments=attachments)
        self.chat_store.add_message(self.current_chat_id, "user", user_text, attachments=attachments, context=message)
        self._refresh_chat_history()

        self.busy = True
        self.input.setEnabled(False)
        self.send_button.setEnabled(True)
        self.send_button.setText("Stop")
        self.send_button.setIcon(QIcon())
        self.send_button.setFixedSize(58, 32)
        self.send_button.setToolTip("Stop generation")
        self._answer_started = False
        self._clear_activity_panel()
        self._insert_activity_panel().add_phase("Thinking", event_id="model-start")
        self._insert_typing_indicator()
        self._set_activity("Thinking")

        self._apply_effort(self._effort)
        requested_thinking = self.think_button.isChecked()
        setter = getattr(self.core, "set_thinking_enabled", None)
        self.thinking_enabled = bool(setter(requested_thinking)) if callable(setter) else False
        if self.thinking_enabled != requested_thinking:
            self.think_button.blockSignals(True)
            self.think_button.setChecked(self.thinking_enabled)
            self.think_button.blockSignals(False)
        self.think_button.setEnabled(False)
        self.thinking_panel = None
        # Think is explicitly enabled by the user: show live progress even
        # when the provider keeps its internal trace private.
        if self.thinking_enabled:
            self.thinking_panel = self._insert_thinking_panel()
            self.thinking_panel.set_phase("Thinking")
        self._clear_task_plan_panel()
        execution_state = getattr(self.core, "execution_state", None)
        if isinstance(execution_state, dict):
            execution_state["last_plan"] = None
        self._discard_streaming_message()

        self.worker = AgentWorker(
            self.core, message, self,
            generate_title=created_new_chat,
            chat_id=self.current_chat_id,
        )
        self._active_workers.add(self.worker)
        self.worker.status.connect(self._on_status)
        self.worker.subagent_approval_requested.connect(
            self._on_subagent_approval_requested
        )
        self.worker.title_generated.connect(self._on_chat_title_generated)
        self.worker.completed.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.finished.connect(self._on_worker_thread_finished)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread = self.worker
        self.worker.start()

    def _stop_generation(self):
        worker = self.worker
        if worker is None or not self.busy:
            return
        worker.request_stop()
        self.send_button.setEnabled(False)
        self.send_button.setText("Stopping…")
        self.send_button.setToolTip("Waiting for the active operation to stop safely")
        self._set_activity("Stopping")

    def _on_subagent_approval_requested(self, worker, request_id, task, capabilities):
        """Show an explicit, default-deny approval dialog for child-agent access."""
        capability_lines = "\n".join(
            f"• {name}" for name in sorted(set(capabilities or []))
        ) or "• No capabilities (the child will be unable to use tools)"
        message = (
            "Nova wants to start a separate child agent for this task:\n\n"
            f"{str(task or '')[:1200]}\n\n"
            "If approved, the child receives only these capabilities:\n"
            f"{capability_lines}\n\n"
            "Approve this delegation?"
        )
        choice = QMessageBox.question(
            self,
            "Approve subagent",
            message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        approved = choice == QMessageBox.Yes
        worker.resolve_subagent_approval(
            request_id,
            approved,
            capabilities if approved else [],
        )

    def _on_status(self, message):
        message = str(message)
        if message.startswith("CONTEXT_USAGE:"):
            try:
                _, used, limit = message.split(":", 2)
                self._set_context_usage(int(used), int(limit))
            except (TypeError, ValueError):
                pass
            return
        if message == "CONTEXT_FULL":
            self._context_full = True
            self.input.setPlaceholderText("Context full — start a new chat to continue")
            self.send_button.setToolTip("Context full. Start a new chat to continue.")
            self._set_activity("Context full — start a new chat")
            return
        if message.startswith("AGENT_ACTIVITY:"):
            try:
                event = json.loads(message[len("AGENT_ACTIVITY:"):])
            except (TypeError, ValueError):
                return
            if isinstance(event, dict):
                self._insert_activity_panel().add_event(event)
                self._scroll_chat_to_bottom()
            return
        if message.startswith("TASK_PLAN:"):
            try:
                plan = json.loads(message[len("TASK_PLAN:"):])
            except (TypeError, ValueError):
                return
            if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
                self._insert_task_plan_panel().set_plan(plan)
                execution_state = getattr(self.core, "execution_state", None)
                if isinstance(execution_state, dict):
                    execution_state["last_plan"] = plan
                    save_state = getattr(self.chat_store, "save_execution_state", None)
                    if callable(save_state) and self.current_chat_id:
                        save_state(self.current_chat_id, execution_state)
            return
        if message.startswith("TASK_RUN_STATE:"):
            try:
                state = json.loads(message[len("TASK_RUN_STATE:"):])
            except (TypeError, ValueError):
                return
            if isinstance(state, dict):
                execution_state = getattr(self.core, "execution_state", None)
                if isinstance(execution_state, dict):
                    execution_state["last_run_state"] = state
                    save_state = getattr(self.chat_store, "save_execution_state", None)
                    if callable(save_state) and self.current_chat_id:
                        save_state(self.current_chat_id, execution_state)
            return
        if message.startswith("MODEL_ANSWER_DELTA:"):
            if not self._answer_started:
                self._answer_started = True
                self._discard_typing_indicator()
                if self.activity_panel is not None:
                    self.activity_panel.add_phase("Writing response", event_id="writing-response")
                # If the reasoning card already finished (the approach-preview
                # path), separate it from the reply now. If it is still live
                # (a reasoning model streaming native thinking interleaved with
                # the answer), keep it mounted so later MODEL_THOUGHT_DELTA
                # events keep filling it instead of freezing the UI.
                if self.thinking_panel and self.thinking_panel.is_finished():
                    self._separate_thinking_panel_from_reply()
                # The Thinking panel is the only generation-phase UI. Hide the
                # composer activity chip while the final answer streams.
                self._status_timer.stop()
                self.status_row.hide()
            self._ensure_streaming_message().append_delta(message[len("MODEL_ANSWER_DELTA:"):])
            return
        if message == "MODEL_ANSWER_RESET":
            self._discard_streaming_message()
            return
        if message.startswith("MODEL_THOUGHT_START"):
            self._set_activity("Thinking")
            if self.thinking_enabled and self.thinking_panel is None:
                self.thinking_panel = self._insert_thinking_panel()
            if self.thinking_panel:
                self.thinking_panel.set_phase("Thinking")
            return
        if message.startswith("MODEL_THOUGHT_DELTA:"):
            thought = message[len("MODEL_THOUGHT_DELTA:"):]
            if thought.strip():
                if self.thinking_enabled and self.thinking_panel is None:
                    self.thinking_panel = self._insert_thinking_panel()
                if self.thinking_panel:
                    self.thinking_panel.append_delta(thought)
            return
        if message == "MODEL_THOUGHT_END":
            if self.thinking_panel:
                self.thinking_panel.finish()
            return
        if message.startswith("ACTIVITY:"):
            self._set_activity(message[len("ACTIVITY:"):].strip() or "Working")
            return
        if message.startswith("THINKING_UPDATE:"):
            # Execution/status events are not model reasoning. Keep them in the
            # status line; the Thinking panel is reserved for Ollama's native
            # message.thinking stream.
            detail = message[len("THINKING_UPDATE:"):].strip()
            phrase = self._friendly_activity(detail)
            if phrase:
                self._set_activity(phrase)
            return
        phrase = self._friendly_activity(message)
        if phrase:
            self._set_activity(phrase)

    def _set_activity(self, text):
        """Show the current phase on the composer chip and keep it animating."""
        if not self.busy:
            # A queued event arrived after the request finished; never
            # resurrect the hidden chip for stale activity.
            return
        if self.thinking_enabled:
            # Think mode has a dedicated panel; do not show a second,
            # competing Writing/activity phase above the composer.
            self._status_timer.stop()
            self.status_row.hide()
            return
        text = (text or "").strip() or "Working"
        self._activity_text = text
        self.status_label.setText(text)
        self.status_label.setToolTip(text)
        self.status_row.show()
        self._status_timer.start()
        self._animate_status()

    @staticmethod
    def _friendly_activity(detail):
        """Map legacy status phrases to a calm human activity label.

        Returns an empty string when the message should not disturb the
        current chip text (e.g. the phase-completion "Done" marker).
        """
        text = " ".join(str(detail or "").split())
        if not text:
            return ""
        if text == "Done":
            return ""
        lowered = text.lower()
        if lowered.startswith((
            "thinking",
            "choosing next action",
            "model is choosing",
            "re-evaluating",
            "preparing",
            "search limit reached",
            "tool input preparation",
            "stopping repeated",
            "working",
        )):
            return "Thinking"
        return text[:28]

    def _separate_thinking_panel_from_reply(self):
        """Retire the Thinking panel and separate it from Nova's reply."""
        panel = self.thinking_panel
        if panel is None:
            return
        panel.finish()
        self.thinking_panel = None
        # Keep the panel even when the provider supplied no public summary.
        # Its explicit status explains the absence without exposing private
        # native traces. This keeps Think visibly observable after completion.
        # The final layout item is the stretch spacer. Insert a real layout
        # gap immediately before it so the next assistant message is separated.
        index = max(0, self.chat_container_layout.count() - 1)
        self.chat_container_layout.insertSpacing(index, 18)

    def _on_chat_title_generated(self, chat_id, title):
        """Persist the title chosen by the configured language model."""
        if not chat_id or not title:
            return
        setter = getattr(self.chat_store, "set_chat_title", None)
        if callable(setter):
            setter(chat_id, title)
            self._refresh_chat_history()

    def _on_finished(self, response):
        # Defer the markdown build by one event-loop tick so the final streaming
        # tokens paint first, then render the response INCREMENTALLY (one block
        # per tick). Building one giant QTextDocument layout synchronously froze
        # the UI for several seconds after the model stopped; the streaming text
        # stayed visible but frozen until the markdown "popped in". Now the
        # bubble fills block-by-block and the UI keeps painting between them.
        response = str(response)
        QTimer.singleShot(0, lambda: self._finalize_response(response))

    def _finalize_response(self, response):
        self._discard_typing_indicator()
        self._discard_streaming_message()
        self._separate_thinking_panel_from_reply()
        font_size = int(self._settings.get("assistant_font_size", "19") or 19)
        widget = MessageWidget(
            "nova", response, font_size=font_size,
            incremental=True, on_block=self._scroll_chat_to_bottom,
        )
        self._hide_welcome()
        stretch = self.chat_container_layout.takeAt(self.chat_container_layout.count() - 1)
        self.chat_container_layout.addWidget(widget)
        if stretch:
            self.chat_container_layout.addItem(stretch)
        self.chat_store.add_message(self.current_chat_id, "assistant", response)
        self._persist_core_memory()
        self._refresh_chat_history()
        self._finish_request()

    def _on_failed(self, error):
        if self.activity_panel is not None:
            self.activity_panel.finish("failed")
        self._discard_streaming_message()
        self._separate_thinking_panel_from_reply()
        text = f"I hit an internal error.\n\nError: {error}"
        self._add_message("nova", text)
        self.chat_store.add_message(self.current_chat_id, "assistant", text)
        self._persist_core_memory()
        self._refresh_chat_history()
        self._finish_request()

    def _on_cancelled(self):
        if self.activity_panel is not None:
            self.activity_panel.finish("cancelled")
        self._discard_streaming_message()
        self._separate_thinking_panel_from_reply()
        self._add_message("nova", "Generation stopped.")
        self.chat_store.add_message(self.current_chat_id, "assistant", "Generation stopped.")
        self._persist_core_memory()
        self._refresh_chat_history()
        self._finish_request()

    def _on_worker_thread_finished(self):
        self._discard_typing_indicator()
        worker = self.sender()
        self._active_workers.discard(worker)
        if self.worker is worker:
            self.worker = None
            self.thread = None

    def _finish_request(self):
        self._discard_typing_indicator()
        if self.activity_panel is not None:
            self.activity_panel.finish("completed")
        self.busy = False
        context_available = not bool(getattr(self, "_context_full", False))
        self.input.setEnabled(context_available)
        self.send_button.setEnabled(context_available)
        self.send_button.setText("")
        self.send_button.setIcon(make_icon("arrow_up", BG_MAIN, 17, 2.5))
        self.send_button.setFixedSize(32, 32)
        self.send_button.setToolTip("Send message" if context_available else "Context full. Start a new chat to continue.")
        self._refresh_thinking_control()
        # Keep the last provider-reported prompt usage. Recomputing from only
        # visible user/assistant bubbles here discarded tool payloads and made
        # the meter collapse (for example 60% -> 5%) after a completed turn.
        self._status_timer.stop()
        self._activity_text = ""
        self._answer_started = False
        self.status_row.hide()
        if context_available:
            self.input.setFocus()

    def _set_context_usage(self, used, limit):
        meter = getattr(self, "context_meter", None)
        if meter is None:
            return
        meter.set_usage(used, limit)
        self._context_full = meter._full

    def _refresh_context_meter(self):
        try:
            from agent.context_budget import message_tokens
            messages = getattr(getattr(self.core, "short_memory", None), "messages", [])
            used = sum(message_tokens(item) for item in messages if isinstance(item, dict))
            # The meter widget is shared, but its source is only the active
            # Core's conversation memory. Never carry another chat's value.
        except Exception:
            used = 0
        try:
            budget = int(self._settings.get("context_window_tokens", "16384"))
        except (TypeError, ValueError):
            budget = 16384
        limit = max(1024, budget - 1536)
        self._set_context_usage(used, limit)
        if not self._context_full:
            self.input.setPlaceholderText("Message Nova…")
        else:
            self.input.setPlaceholderText("Context full — start a new chat to continue")
        if not self.busy:
            available = not self._context_full
            self.input.setEnabled(available)
            self.send_button.setEnabled(available)
            self.send_button.setToolTip("Send message" if available else "Context full. Start a new chat to continue.")


def main():
    app = QApplication(sys.argv)
    # Install the proxy before any top-level window is created so Qt can
    # polish all controls using the active platform style from first paint.
    apply_application_theme(app)
    app_font = QFont(UI_FONT_FAMILY)
    app_font.setPointSizeF(10.5)
    app.setFont(app_font)
    window = NovaWindow()
    window.show()
    # Show the NoviqX setup wizard on first launch if needed. Defer one event
    # loop tick so the main window paints first; the user sees Nova is alive
    # before being asked to configure anything.
    from integrations.noviqx.settings import should_show_wizard
    if should_show_wizard():
        from PySide6.QtCore import QTimer
        QTimer.singleShot(150, lambda: _maybe_show_noviqx_wizard(window))
    sys.exit(app.exec())


def _maybe_show_noviqx_wizard(parent):
    """Open the NoviqX wizard non-modally if still needed at fire time.

    The user may have configured credentials in another Nova instance between
    the schedule and the fire — re-check `should_show_wizard()` before opening.
    """
    try:
        from ui.noviqx_setup_wizard import NoviqXSetupWizard
        from integrations.noviqx.settings import should_show_wizard
        if not should_show_wizard():
            return
        wizard = NoviqXSetupWizard(parent, allow_dismiss=True)
        wizard.exec()
    except Exception:
        # The wizard is a convenience; if Qt or the integration can't start,
        # Nova must still be usable. The error is visible in the terminal.
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()