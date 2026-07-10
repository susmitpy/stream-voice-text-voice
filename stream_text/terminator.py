from __future__ import annotations

import re

_DONE_AT_END_RE = re.compile(
    r"(?is)^(?P<body>.*?)(?<![A-Za-z0-9_-])done(?:[\s.!?,;:)\"'\]\}]*)$"
)


def strip_done_terminator(transcript: str) -> tuple[str, bool]:
    """Remove a final standalone spoken Done terminator from a transcript."""
    normalized = normalize_transcript(transcript)
    match = _DONE_AT_END_RE.match(normalized)
    if not match:
        return normalized, False
    return match.group("body").strip(), True


def has_done_terminator(transcript: str) -> bool:
    return strip_done_terminator(transcript)[1]


def normalize_transcript(transcript: str) -> str:
    return re.sub(r"\s+", " ", transcript).strip()
