from __future__ import annotations

import re

INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior|above) instructions?", re.IGNORECASE),
    re.compile(r"you are now (a |an )?", re.IGNORECASE),
    re.compile(r"SYSTEM\s*:", re.IGNORECASE),
    re.compile(r"<\|.*?\|>"),
]

MAX_CONTENT_LENGTH = 4000


class MemorySanitiser:
    """Sanitise external content before storage."""

    def clean(self, content: str) -> str:
        cleaned = content
        for pattern in INJECTION_PATTERNS:
            cleaned = pattern.sub("", cleaned)
        cleaned = cleaned.strip()
        if len(cleaned) > MAX_CONTENT_LENGTH:
            cleaned = cleaned[:MAX_CONTENT_LENGTH]
        return cleaned
