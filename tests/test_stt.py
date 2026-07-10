from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from types import SimpleNamespace

from stream_text.stt import FasterWhisperTranscriber, SpeechSegment, VadSegmenter


@dataclass(frozen=True)
class FakeTranscriptSegment:
    text: str


class FakeWhisperModel:
    def __init__(self) -> None:
        self.transcribe_kwargs: dict[str, object] = {}

    def transcribe(self, _audio, **kwargs):
        self.transcribe_kwargs = kwargs
        return [FakeTranscriptSegment("Tell me a long story done")], object()


def test_transcriber_forces_configured_language() -> None:
    model = FakeWhisperModel()
    transcriber = FasterWhisperTranscriber(language="en")
    transcriber._model = model

    text = transcriber.transcribe_sync(SpeechSegment(b"\x00\x00", 16_000))

    assert text == "Tell me a long story done"
    assert model.transcribe_kwargs["language"] == "en"


def test_transcriber_allows_language_detection() -> None:
    model = FakeWhisperModel()
    transcriber = FasterWhisperTranscriber(language=None)
    transcriber._model = model

    transcriber.transcribe_sync(SpeechSegment(b"\x00\x00", 16_000))

    assert model.transcribe_kwargs["language"] is None


def test_vad_segmenter_flushes_active_segment_at_stream_end(monkeypatch) -> None:
    class FakeVad:
        def __init__(self, _aggressiveness: int) -> None:
            pass

        def is_speech(self, _frame: bytes, _sample_rate: int) -> bool:
            return True

    monkeypatch.setitem(sys.modules, "webrtcvad", SimpleNamespace(Vad=FakeVad))

    async def frames():
        yield b"first"
        yield b"second"

    async def collect_segments():
        segmenter = VadSegmenter(start_frames=2, end_frames=10)
        return [segment async for segment in segmenter.segments(frames())]

    segments = asyncio.run(collect_segments())

    assert len(segments) == 1
    assert segments[0] == SpeechSegment(b"firstsecond", 16_000)
