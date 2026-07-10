from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from .config import Settings
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stream-text",
        description="Stream microphone speech to Gemini and play a local Piper response.",
    )
    parser.add_argument("--whisper-model", help="faster-whisper model size or path.")
    parser.add_argument("--whisper-device", help="Whisper device, for example cpu or cuda.")
    parser.add_argument(
        "--whisper-language",
        help="Whisper language code, for example en. Use auto for language detection.",
    )
    parser.add_argument("--gemini-model", help="Gemini model id.")
    parser.add_argument("--piper-model", help="Path to Piper .onnx voice model.")
    parser.add_argument("--piper-config", help="Path to Piper .onnx.json config.")
    parser.add_argument("--sample-rate", type=int, help="Microphone sample rate.")
    parser.add_argument("--debug", action="store_true", help="Show debug tracebacks.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(dotenv_path=Path.cwd() / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env(
        whisper_model=args.whisper_model,
        whisper_device=args.whisper_device,
        whisper_language=args.whisper_language,
        gemini_model=args.gemini_model,
        piper_model=args.piper_model,
        piper_config=args.piper_config,
        sample_rate=args.sample_rate,
        debug=args.debug,
    )

    try:
        asyncio.run(run_pipeline(settings))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"stream-text: {exc}", file=sys.stderr)
        if settings.debug:
            raise
        return 1
    return 0
