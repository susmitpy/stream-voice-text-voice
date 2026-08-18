from __future__ import annotations

import asyncio

import pyautogui

from .audio_input import MicrophoneSource
from .config import Settings
from .stt import FasterWhisperTranscriber, transcribe_microphone
from .terminator import normalize_transcript


async def run_pipeline(settings: Settings) -> None:
    settings.validate_runtime()

    transcriber = FasterWhisperTranscriber(
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        language=settings.whisper_language,
    )

    print("Loading model...", flush=True)
    await asyncio.to_thread(transcriber.preload)

    source = MicrophoneSource(
        sample_rate=settings.sample_rate,
        frame_ms=settings.frame_ms,
    )

    print("Listening for 'Go Ahead'...")

    try:
        # We process speech continuously
        async for text in transcribe_microphone(
            frames=source.frames(),
            sample_rate=settings.sample_rate,
            frame_ms=settings.frame_ms,
            vad_aggressiveness=settings.vad_aggressiveness,
            vad_start_frames=settings.vad_start_frames,
            vad_end_frames=settings.vad_end_frames,
            transcriber=transcriber,
        ):
            print(f"[stt] {text}")
            normalized = normalize_transcript(text).lower()
            if "go ahead" in normalized or "go aed":
                print(">>> Keyword detected! Pressing right arrow.")
                pyautogui.press('right')

    except asyncio.CancelledError:
        pass
    except BaseException:
        raise
