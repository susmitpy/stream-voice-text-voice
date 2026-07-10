from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL
    whisper_model: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_language: str | None = "en"
    piper_model: Path | None = None
    piper_config: Path | None = None
    sample_rate: int = 16_000
    frame_ms: int = 30
    vad_aggressiveness: int = 2
    vad_start_frames: int = 3
    vad_end_frames: int = 18
    tts_min_chars: int = 24
    tts_max_chars: int = 220
    tts_latency_seconds: float = 0.8
    debug: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        whisper_model: str | None = None,
        whisper_device: str | None = None,
        whisper_language: str | None = None,
        gemini_model: str | None = None,
        piper_model: str | None = None,
        piper_config: str | None = None,
        sample_rate: int | None = None,
        debug: bool = False,
    ) -> "Settings":
        language = (
            whisper_language
            if whisper_language is not None
            else os.getenv("WHISPER_LANGUAGE", "en")
        )
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            whisper_model=whisper_model or os.getenv("WHISPER_MODEL", "small"),
            whisper_device=whisper_device or os.getenv("WHISPER_DEVICE", "cpu"),
            whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
            whisper_language=_optional_language(language),
            piper_model=_optional_path(piper_model or os.getenv("PIPER_MODEL")),
            piper_config=_optional_path(piper_config or os.getenv("PIPER_CONFIG")),
            sample_rate=sample_rate or _env_int("AUDIO_SAMPLE_RATE", 16_000),
            frame_ms=_env_int("AUDIO_FRAME_MS", 30),
            vad_aggressiveness=_env_int("VAD_AGGRESSIVENESS", 2),
            vad_start_frames=_env_int("VAD_START_FRAMES", 3),
            vad_end_frames=_env_int("VAD_END_FRAMES", 18),
            tts_min_chars=_env_int("TTS_MIN_CHARS", 24),
            tts_max_chars=_env_int("TTS_MAX_CHARS", 220),
            tts_latency_seconds=_env_float("TTS_LATENCY_SECONDS", 0.8),
            debug=debug,
        )

    def validate_runtime(self) -> None:
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required.")
        if self.piper_model is None:
            raise ValueError("PIPER_MODEL or --piper-model is required.")
        if not self.piper_model.exists():
            raise ValueError(f"Piper model file does not exist: {self.piper_model}")
        if self.piper_config is not None and not self.piper_config.exists():
            raise ValueError(f"Piper config file does not exist: {self.piper_config}")
        if self.sample_rate not in {8000, 16000, 32000, 48000}:
            raise ValueError("AUDIO_SAMPLE_RATE must be one of 8000, 16000, 32000, 48000.")
        if self.frame_ms not in {10, 20, 30}:
            raise ValueError("AUDIO_FRAME_MS must be one of 10, 20, 30.")


def _optional_path(value: str | None) -> Path | None:
    if value is None or not value.strip():
        return None
    return Path(value).expanduser()


def _optional_language(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "auto", "detect"}:
        return None
    return normalized


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value)
