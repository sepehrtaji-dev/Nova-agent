"""Conservative, deterministic routing between conversation and tool use.

Small local models are easily distracted by a large tool menu. Keep ordinary
conversation out of the tool loop and expose tools only when the current user
turn asks for an observable action or current external information.
"""
from __future__ import annotations

import re


_VAGUE_BUILD_TARGET = re.compile(
    r"\b(?:something|anything|something\s+(?:small|simple|fun|cool)|"
    r"a\s+(?:small|simple|fun|cool)\s+project|a\s+project|"
    r"a\s+little\s+project|some\s+little\s+thing)\b",
    re.IGNORECASE,
)
_BUILD_VERB = re.compile(r"\b(?:build|make|create|code|develop|program)\b", re.IGNORECASE)
_EXPLORATORY = re.compile(
    r"\b(?:i(?:'m| am)\s+bored|i\s+(?:want|wanna|would\s+like)\s+to|"
    r"i(?:'d|\s+would)\s+like\s+to|i\s+(?:feel\s+like|am\s+thinking\s+about)|"
    r"maybe\s+(?:we\s+could|i\s+could)|thinking\s+of)\b",
    re.IGNORECASE,
)

# Verbs that describe a concrete operation the agent can perform. This is a
# routing hint, not a substitute for tool permissions or input validation.
_ACTION = re.compile(
    r"\b(?:create|build|implement|make|write|generate|edit|update|modify|"
    r"fix|debug|repair|run|execute|test|install|open|read|inspect|review|"
    r"search|look\s+up|look\s+for|research|browse|google|find\s+out|fetch|find|list|show|compare|commit|push|pull|"
    r"branch|merge|delete|remove|rename|move|save|export|launch|dispatch|rerun|cancel|publish)\b",
    re.IGNORECASE,
)
_EXPLICIT_REQUEST = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|"
    r"i\s+need\s+you\s+to\s+|i\s+want\s+you\s+to\s+|"
    r"let['’]s\s+|go\s+ahead\s+and\s+|now\s+)?"
    r"(?:create|build|implement|make|write|generate|edit|update|modify|"
    r"fix|debug|repair|run|execute|test|install|open|read|inspect|review|"
    r"search|look\s+up|look\s+for|research|browse|google|find\s+out|fetch|find|list|show|compare|commit|push|pull|"
    r"branch|merge|delete|remove|rename|move|save|export|launch|dispatch|rerun|cancel|publish)\b",
    re.IGNORECASE,
)
_LIVE_OR_RESEARCH = re.compile(
    r"\b(?:latest|current|currently|today|right\s+now|this\s+week|"
    r"recent|up[- ]to[- ]date|news|sources?|citations?|on\s+the\s+web|"
    r"search\s+the\s+web|look\s+up|research)\b",
    re.IGNORECASE,
)
_EXPLANATION_ONLY = re.compile(
    r"^(?:what|why|when|where|who|which|how|explain|describe|define|"
    r"tell\s+me|teach\s+me|what['’]s|what\s+is|how\s+does|how\s+do\s+i)\b",
    re.IGNORECASE,
)
_RESOURCE_REFERENCE = re.compile(
    r"(?:\bthis\s+(?:file|folder|project|repo|repository|codebase)\b|"
    r"\b(?:in|inside|within)\s+(?:the\s+)?(?:project|repo|repository|codebase)\b|"
    r"\b[\w./-]+\.(?:md|markdown|py|js|ts|tsx|jsx|java|cpp|h|rs|go|json|ya?ml|toml)\b)",
    re.IGNORECASE,
)
# Persian routing is deliberately phrase-based: \b is not reliable for all
# Persian/Arabic-script word boundaries in Python's Unicode regex engine.
_PERSIAN_ACTION = (
    "بساز", "ایجاد کن", "درست کن", "بنویس", "ویرایش کن", "تغییر بده",
    "اصلاح کن", "فیکس کن", "رفع کن", "برطرف کن", "اجرا کن", "ران کن",
    "تست کن", "باز کن", "بخوان", "بخون", "بررسی کن", "تحلیل کن",
    "جستجو کن", "جست‌وجو کن", "سرچ کن", "پیدا کن", "لیست کن",
    "نمایش بده", "نشون بده", "مقایسه کن", "دانلود کن", "ذخیره کن",
)
_PERSIAN_RESEARCH = (
    "سرچ", "جستجو", "جست‌وجو", "توی اینترنت", "در اینترنت", "در وب",
    "آنلاین", "خبرهای جدید", "آخرین اخبار", "تحقیق کن", "منابع را پیدا",
)
_PERSIAN_VAGUE = ("یه چیز کوچیک", "یک چیز کوچک", "یه پروژه کوچیک",
                  "یک پروژه کوچک", "یه چیز ساده", "یک چیز ساده")
_PERSIAN_EXPLORATORY = ("حوصلم سر رفته", "حوصله‌ام سر رفته", "حوصله ام سر رفته",
                        "دلم می‌خواد", "دلم میخواد", "شاید بد نباشه")


def requires_clarification_before_action(message: str) -> bool:
    """True when the user expresses interest but has not selected a target."""
    text = " ".join(str(message or "").split())
    english_vague = bool(
        text and _EXPLORATORY.search(text) and _BUILD_VERB.search(text)
        and _VAGUE_BUILD_TARGET.search(text)
    )
    lowered = text.casefold()
    persian_vague = (
        any(phrase in lowered for phrase in _PERSIAN_EXPLORATORY)
        and any(phrase in lowered for phrase in ("بساز", "درست کنیم", "ایجاد کنیم", "بسازیم"))
        and any(phrase in lowered for phrase in _PERSIAN_VAGUE)
    )
    return english_vague or persian_vague


def should_use_tools(message: str) -> bool:
    """Whether the current turn actually needs tools rather than conversation.

    Default is conversation. A concrete imperative, a specific operation on a
    referenced project resource, or a request for fresh external information
    opts into tools. Mere interest, broad questions, and ideation do not.
    """
    text = " ".join(str(message or "").split())
    if not text or requires_clarification_before_action(text):
        return False

    if re.fullmatch(r"(?:prs?|pull requests?|issues?)", text, re.IGNORECASE):
        return True
    lowered = text.casefold()
    if any(phrase in lowered for phrase in _PERSIAN_RESEARCH):
        return True
    if any(phrase in lowered for phrase in _PERSIAN_ACTION):
        return True
    if re.search(r"\b(?:github|noviqx)\b", text, re.IGNORECASE) and _ACTION.search(text):
        return True

    if _LIVE_OR_RESEARCH.search(text):
        return True

    if _EXPLICIT_REQUEST.search(text):
        return True

    # Concrete first-person requests such as "I want to build a calculator"
    # are actionable; vague targets are handled by the clarification gate.
    if _EXPLORATORY.search(text) and _ACTION.search(text):
        return bool(_RESOURCE_REFERENCE.search(text) or re.search(
            r"\b(?:calculator|todo|to-do|website|app|script|program|game|"
            r"function|class|file|module|feature|bug|test|repository|repo)\b",
            text,
            re.IGNORECASE,
        ))

    # Questions about a concrete local artifact need read-only discovery.
    if _EXPLANATION_ONLY.search(text) and _RESOURCE_REFERENCE.search(text):
        return True

    # A direct request to diagnose a supplied error/traceback is an action;
    # a general question about an error category remains conversational.
    if re.search(r"\b(?:fix|debug|diagnose|investigate)\b", text, re.IGNORECASE):
        return True

    return False
