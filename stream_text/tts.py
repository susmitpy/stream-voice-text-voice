from __future__ import annotations

import io
import re
import wave
from dataclasses import dataclass
from html import unescape
from pathlib import Path


@dataclass(frozen=True)
class SynthesizedAudio:
    pcm: bytes
    sample_rate: int
    channels: int
    sample_width: int


class PiperSynthesizer:
    def __init__(self, model_path: Path, config_path: Path | None = None) -> None:
        self.model_path = model_path
        self.config_path = config_path
        self._voice = None

    def _load_voice(self):
        if self._voice is None:
            from piper.voice import PiperVoice

            kwargs = {}
            if self.config_path is not None:
                kwargs["config_path"] = str(self.config_path)
            self._voice = PiperVoice.load(str(self.model_path), **kwargs)
        return self._voice

    def preload(self) -> None:
        self._load_voice()

    def synthesize(self, text: str) -> SynthesizedAudio:
        text = sanitize_text_for_speech(text)
        voice = self._load_voice()
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        wav_buffer.seek(0)
        with wave.open(wav_buffer, "rb") as wav_file:
            pcm = wav_file.readframes(wav_file.getnframes())
            return SynthesizedAudio(
                pcm=pcm,
                sample_rate=wav_file.getframerate(),
                channels=wav_file.getnchannels(),
                sample_width=wav_file.getsampwidth(),
            )


_FENCED_CODE_MARKER_RE = re.compile(
    r"(?m)^\s*(?:```|~~~)[A-Za-z0-9_+.-]*\s*$"
)
_REFERENCE_DEFINITION_RE = re.compile(r"(?m)^\s*\[[^\]]+\]:\s+\S+.*$")
_TABLE_SEPARATOR_RE = re.compile(
    r"(?m)^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)
_HORIZONTAL_RULE_RE = re.compile(r"(?m)^\s*(?:[-*_]\s*){3,}$")
_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}(?:\s+|$)")
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>\s?")
_LIST_MARKER_RE = re.compile(r"(?m)^\s*(?:[-+*]\s+|\d{1,3}[.)]\s+)")
_TASK_MARKER_RE = re.compile(r"(?i)\[[ x]\]\s*")
_IMAGE_LINK_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_REFERENCE_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_AUTOLINK_RE = re.compile(r"<(?:https?://|mailto:)[^>\s]+>")
_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+")
_HTML_TAG_RE = re.compile(r"</?[^>]+>")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_ESCAPED_MARKDOWN_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>])")
_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_text_for_speech(text: str) -> str:
    """Remove Markdown/control formatting that should not be spoken by Piper."""
    text = unescape(text)
    text = _ESCAPED_MARKDOWN_RE.sub(r"\1", text)
    text = _FENCED_CODE_MARKER_RE.sub("", text)
    text = _REFERENCE_DEFINITION_RE.sub("", text)
    text = _TABLE_SEPARATOR_RE.sub("", text)
    text = _HORIZONTAL_RULE_RE.sub("", text)
    text = _IMAGE_LINK_RE.sub(r"\1", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _REFERENCE_LINK_RE.sub(r"\1", text)
    text = _AUTOLINK_RE.sub("", text)
    text = _URL_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _HEADING_RE.sub("", text)
    text = _BLOCKQUOTE_RE.sub("", text)
    text = _LIST_MARKER_RE.sub("", text)
    text = _TASK_MARKER_RE.sub("", text)
    text = text.replace("|", " ")
    text = text.replace("~~", "")
    text = text.replace("***", "")
    text = text.replace("___", "")
    text = text.replace("**", "")
    text = text.replace("__", "")
    text = text.replace("*", "")
    text = re.sub(r"(?<=\w)_(?=\w)", " ", text)
    text = text.replace("_", "")
    text = text.replace("`", "")
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return _WHITESPACE_RE.sub(" ", text).strip()
