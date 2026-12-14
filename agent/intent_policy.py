"""Conservative action gating for exploratory, underspecified user messages."""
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


def requires_clarification_before_action(message: str) -> bool:
    """True when the user expresses interest but has not selected a concrete task.

    This is a conservative execution gate, not a general intent classifier.
    It prevents vague wishes from becoming file writes or other tool actions.
    """
    text = " ".join(str(message or "").split())
    if not text or not _EXPLORATORY.search(text):
        return False
    return bool(_BUILD_VERB.search(text) and _VAGUE_BUILD_TARGET.search(text))
