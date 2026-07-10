from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterable
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechSegment:
    pcm16: bytes
    sample_rate: int


class VadSegmenter:
    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        frame_ms: int = 30,
        aggressiveness: int = 2,
        start_frames: int = 3,
        end_frames: int = 18,
        max_segment_seconds: float = 15.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.aggressiveness = aggressiveness
        self.start_frames = start_frames
        self.end_frames = end_frames
        self.max_segment_frames = int(max_segment_seconds * 1000 / frame_ms)

    async def segments(self, frames: AsyncIterable[bytes]) -> AsyncIterable[SpeechSegment]:
        import webrtcvad

        vad = webrtcvad.Vad(self.aggressiveness)
        pre_roll: deque[bytes] = deque(maxlen=max(self.start_frames, 1))
        active: list[bytes] = []
        voiced_count = 0
        silence_count = 0

        async for frame in frames:
            is_speech = vad.is_speech(frame, self.sample_rate)

            if not active:
                pre_roll.append(frame)
                voiced_count = voiced_count + 1 if is_speech else 0
                if voiced_count >= self.start_frames:
                    active.extend(pre_roll)
                    pre_roll.clear()
                    silence_count = 0
                continue

            active.append(frame)
            if is_speech:
                silence_count = 0
            else:
                silence_count += 1

            if silence_count >= self.end_frames or len(active) >= self.max_segment_frames:
                segment = b"".join(active)
                active.clear()
                voiced_count = 0
                silence_count = 0
                if segment:
                    yield SpeechSegment(segment, self.sample_rate)

        if active:
            segment = b"".join(active)
            if segment:
                yield SpeechSegment(segment, self.sample_rate)


class FasterWhisperTranscriber:
    def __init__(
        self,
        *,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "en",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = None

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def preload(self) -> None:
        self._load_model()

    async def transcribe(self, segment: SpeechSegment) -> str:
        return await asyncio.to_thread(self.transcribe_sync, segment)

    def transcribe_sync(self, segment: SpeechSegment) -> str:
        import numpy as np

        audio = np.frombuffer(segment.pcm16, dtype="<i2").astype("float32") / 32768.0
        model = self._load_model()
        transcript_segments, _info = model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            vad_filter=False,
        )
        return " ".join(part.text.strip() for part in transcript_segments).strip()


async def transcribe_microphone(
    *,
    frames: AsyncIterable[bytes],
    sample_rate: int,
    frame_ms: int,
    vad_aggressiveness: int,
    vad_start_frames: int,
    vad_end_frames: int,
    transcriber: FasterWhisperTranscriber,
) -> AsyncIterable[str]:
    segmenter = VadSegmenter(
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        aggressiveness=vad_aggressiveness,
        start_frames=vad_start_frames,
        end_frames=vad_end_frames,
    )

    async for segment in segmenter.segments(frames):
        text = await transcriber.transcribe(segment)
        if text:
            yield text
